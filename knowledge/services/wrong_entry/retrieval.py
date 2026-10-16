"""Question-level multi-view retrieval, with published generations as a pre-search filter."""
from collections import defaultdict
import re

from knowledge.schema.wrong_entry_semantic import QuestionCandidate, QuestionSnapshot, RetrievalResult, stable_key
from knowledge.services.wrong_entry.normalize import normalize_html
from knowledge.services.wrong_entry.relation_judge import RelationJudge
from knowledge.services.wrong_entry.structure_extractor import StructureExtractor
from knowledge.services.wrong_entry.token_guard import TokenGuard
from knowledge.services.wrong_entry.view_builder import build_views


def infer_intent(query, plan=None, has_current=False):
    plan = plan or {}
    explicit = plan.get('retrieval_intent')
    if explicit in ('explain', 'same_type', 'transfer', 'related', 'siblings', 'same_error', 'duplicate'):
        return explicit
    if re.search(r'同.*错因|相同错误|同样.*错', query):
        return 'same_error'
    if re.search(r'查重|重复题|同一道题', query):
        return 'duplicate'
    if re.search(r'同[一组]*材料|同.*题组|兄弟题', query):
        return 'siblings'
    if re.search(r'迁移|同.*解法|同.*方法', query):
        return 'transfer'
    if re.search(r'相似|类似|同[类型]|变式|举一反三', query):
        return 'same_type'
    if re.search(r'相关|关联|先修', query):
        return 'related'
    return 'explain' if has_current else 'related'


class RetrievalService:
    def __init__(self, manifest, vector_repo, embedder, graph_repo=None, config=None):
        from knowledge.services.wrong_entry.config import SemanticConfig
        self.manifest, self.vector_repo, self.embedder, self.graph_repo = manifest, vector_repo, embedder, graph_repo
        self.config = config or SemanticConfig.from_env()
        self.judge = RelationJudge()

    @staticmethod
    def fuse(channels, limit=200):
        scores, routes = defaultdict(float), defaultdict(list)
        for channel, keys in channels.items():
            # Same question: at most one rank contribution in each semantic channel.
            unique = list(dict.fromkeys(keys))
            for rank, key in enumerate(unique, 1):
                scores[key] += 1.0 / (60 + rank)
                routes[key].append(channel)
        return [(key, scores[key], routes[key]) for key in sorted(scores, key=lambda x: (-scores[x], x))[:limit]]

    def search(self, scope, query, current_entry_id='', intent='related', *, persist_findings=True):
        result = RetrievalResult(intent=intent)
        active = self.manifest.active(scope)
        # Deduplicate memberships before searching, without mixing different source revisions.
        rows = {}
        for row in active:
            q = row['snapshot']
            previous = rows.get(q.question_key)
            if previous and previous['snapshot'].content_hash != q.content_hash:
                result.warnings.append('同题在不同索引范围存在不同版本，使用最新已发布来源快照。')
            if not previous or (q.source_updated_at, row['active_generation']) > (previous['snapshot'].source_updated_at, previous['active_generation']):
                rows[q.question_key] = row
        source_row = next((r for r in rows.values() if r['snapshot'].entry_id == current_entry_id), None)
        source = source_row['snapshot'] if source_row else None
        if intent == 'explain':
            if source:
                result.candidates = [QuestionCandidate(question=source, generation=source_row['active_generation'], channels=['direct'])]
            else:
                result.warnings.append('当前题没有可用的已发布语义索引。')
            return result
        if intent in ('siblings', 'same_error', 'transfer', 'duplicate') and not source:
            result.warnings.append('需要先选择一道归属已校验且已建立语义索引的源题。')
            return result
        if intent == 'same_error' and not source.observed_answer:
            result.warnings.append('当前题没有个人作答观察，无法判断同错因。')
            return result
        if source:
            targets = {k: r for k, r in rows.items() if k != source.question_key}
        else:
            targets = rows
        if intent in ('same_type', 'transfer'):
            targets = {k: r for k, r in targets.items() if r['snapshot'].question_kind not in ('note', 'demo')}
        if not targets:
            return result
        channels = {}
        comparison_source = source
        if intent == 'siblings':
            channels['material'] = [k for k, r in targets.items() if source.material and r['snapshot'].material
                and source.material.material_key == r['snapshot'].material.material_key
                and source.material.content_hash == r['snapshot'].material.content_hash]
        else:
            seed = source
            if seed is None:
                text, images, _ = normalize_html(query)
                seed = QuestionSnapshot(question_key=stable_key('ephemeral_query', query), tenant_id=scope.tenant_id,
                    entry_id='__query__', notebook_id='', stem=text, asset_refs=images, content_hash=stable_key(text))
                seed.structure = StructureExtractor().extract(seed)
            comparison_source = seed
            wanted = {'error_observation'} if intent == 'same_error' else {'stem', 'structure'}
            if intent == 'transfer' and source.reference_text:
                wanted.add('method')
            drafts = [d for d in build_views(seed) if d.view_type in wanted
                      and not (d.view_type == 'structure' and seed.structure.family == 'unknown')]
            views = TokenGuard(self.embedder.tokenizer, self.config.token_limit).prepare(seed, drafts, 'query', 0, self.embedder.version)
            encoded = self.embedder.encode_texts([v.content for v in views])
            by_gen = {r['active_generation']: key for key, r in targets.items()}
            generations = list(by_gen)
            ranked = defaultdict(dict)
            for view, (dense, sparse) in zip(views, encoded):
                for start in range(0, len(generations), 256):
                    # Filter obsolete rows BEFORE ranking, so inactive versions cannot crowd out valid candidates.
                    hits = self.vector_repo.search(scope, generations[start:start + 256], view.view_type,
                        dense, sparse, self.embedder.version, limit=min(16384, self.config.candidates_per_channel * 4))
                    for rank, hit in enumerate(hits, 1):
                        entity = hit.get('entity', {})
                        key = by_gen.get(entity.get('generation'))
                        if (key is None or entity.get('question_key') != key
                                or not scope.permits(entity.get('tenant_id'), entity.get('kb_id'), entity.get('notebook_id'))):
                            continue
                        ranked[view.view_type][key] = max(ranked[view.view_type].get(key, 0), 1.0 / (60 + rank))
            for channel, scores in ranked.items():
                channels[channel] = sorted(scores, key=lambda k: (-scores[k], k))[:self.config.candidates_per_channel]
            if source_row and self.graph_repo:
                try:
                    graph = self.graph_repo.candidates(scope, source_row['active_generation'], generations, self.config.max_candidates)
                    channels['graph'] = list(dict.fromkeys(by_gen[r['generation']] for r in graph if r['generation'] in by_gen))
                except Exception:
                    result.graph_available = False
                    result.warnings.append('图关系暂不可用，以下为已发布向量版本的候选。')
        ranked = self.fuse(channels, self.config.max_candidates)
        current = {r['active_generation'] for r in self.manifest.active(scope)}
        for key, score, routes in ranked:
            row = targets[key]
            if row['active_generation'] not in current:
                continue
            q = row['snapshot']
            findings = self.judge.compare(comparison_source, q, intent) if comparison_source else []
            allowed = {'same_type': {'SAME_TYPE'}, 'transfer': {'METHOD_TRANSFER', 'SAME_TYPE'},
                       'siblings': {'SHARES_MATERIAL'}, 'same_error': {'SAME_ERROR'}, 'duplicate': {'DUPLICATE_CANDIDATE'}}.get(intent)
            if allowed and not any(f.relation_kind in allowed and f.status != 'rejected' for f in findings):
                continue
            result.candidates.append(QuestionCandidate(question=q, generation=row['active_generation'],
                rank_score=score, channels=routes, findings=findings))
            if len(result.candidates) >= self.config.result_limit:
                break
        result.exhausted = len(result.candidates) < self.config.result_limit
        if intent == 'same_error':
            result.warnings.append('作答记录尚无可靠步骤级诊断，同错因关系仅为不确定候选。')
        if persist_findings and source_row and self.graph_repo and result.graph_available:
            try:
                for candidate in result.candidates:
                    if candidate.findings:
                        target = targets[candidate.question.question_key]
                        self.graph_repo.save_findings(source_row, target, candidate.findings)
            except Exception:
                result.graph_available = False
                result.warnings.append('本次题对关系声明未能持久化，保留为当前检索候选。')
        return result
