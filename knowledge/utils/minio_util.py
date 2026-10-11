import os
import logging
import tabnanny
import tarfile

from minio import Minio
from minio.error import S3Error
from knowledge.core.env import load_project_env
load_project_env()

def get_minio_client():
    #1.实例化MinIO客户端
    try:
        # 服务端端口
        client = Minio(os.getenv("MINIO_ENDPOINT"),

                         # 访问的key
                         access_key = os.getenv("MINIO_ACCESS_KEY"),

                         # 访问的秘钥
                         secret_key = os.getenv("MINIO_SECRET_KEY"),

                         # 使用HTTP协议
                         secure = False
                       )
        #2.判断桶是否存在
        # 2. 判断通是否存在
        bucket_name = os.getenv("MINIO_BUCKET_NAME")
        bucket_exists = client.bucket_exists(bucket_name)
        if not bucket_exists:
            client.make_bucket(bucket_name)
            logging.info(f"桶:{bucket_name} 不存在")
        else:
            logging.info(f"桶:{bucket_name} 已经存在")
        #3.返回MioIO客户端
        # 3. 返回MinIo客户端
        return client
    except S3Error as e:
        logging.exception(f"MinIO客户端创建失败: {e}")
        return None



if __name__ == "__main__":
    client = get_minio_client()
    source_file = "C:\\Users\\Spider\\Pictures\\666.png"

    bucket_name = "test"
    destination_file = "666.png"

    # Make the bucket if it doesn't exist.
    found = client.bucket_exists(bucket_name)
    if not found:
        client.make_bucket(bucket_name)
        print("Created bucket", bucket_name)
    else:
        print("Bucket", bucket_name, "already exists")

    client.fput_object(
        bucket_name, destination_file, source_file,
    )
    print(
        source_file, "successfully uploaded as object",
        destination_file, "to bucket", bucket_name,
    )

