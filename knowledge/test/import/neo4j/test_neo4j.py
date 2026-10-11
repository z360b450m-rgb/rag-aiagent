import os
from knowledge.core.env import load_project_env

load_project_env()

from neo4j import GraphDatabase

#============1.建立链接==========
URI = os.environ["NEO4J_URI"]
AUTH = (os.environ["NEO4J_USERNAME"], os.environ["NEO4J_PASSWORD"])
DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")

driver = GraphDatabase.driver(URI,auth=AUTH)
driver.verify_connectivity()
print('连接成功')

with driver.session(database=DATABASE) as session:
    #先清空
    session.run("MATCH (n) DETACH DELETE n").consume()
    # consume() 就是告诉驱动"我不需要逐行读取结果了，直接跑完这条语句，给我个执行摘要就行"。确保上一步做完了，再做下一步"
    # 返回 ResultSummary——里面包含执行统计信息，比如删除了多少节点、多少关系、耗时多少等
    session.run(
        "CREATE (:Customer{name: $name , age: $age, vip: $vip})",
        name="李四", age=28, vip=True,
    ).consume()

    session.run(
        "CREATE (:Customer{name: $name , age: $age, vip: $vip})",
        name="张三", age=28, vip=True,
    ).consume()

    session.run("""
             MATCH (a:Customer {name: $a_name}), (b:Customer {name: $b_name})
             CREATE (a)-[:FRIEND]->(b)
         """, a_name="张三", b_name="李四").consume()

    session.run("""
                 MATCH (a:Customer {name: $a_name}), (b:Customer {name: $b_name})
                 CREATE (a)-[:FRIEND]->(b)
             """, b_name="张三", a_name="李四").consume()

    result = session.run(
        """
        MATCH (a:Customer)-[:FRIEND]->(b:Customer) RETURN a.name AS nameA , b.name AS nameB
             """,
    )

    for record in result:
        print(record.data())

    result=session.run(
        """
        MATCH (c:Customer{name: $name}) SET c.age=$age RETURN c.name AS name , c.age AS age
        """,name="张三",age=18
    )
    print(result.data())

    session.run('MATCH (c:Customer {name: $name}) DETACH DELETE c', name="李四").consume()
    print("李四已删除")



