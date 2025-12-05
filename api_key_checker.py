"""
API Key 检查工具
支持检查以下服务的 API Key 有效性：
- OpenAI
- DeepSeek
- 阿里百炼（DashScope）
- 腾讯混元（Hunyuan）
"""
import requests
import json
import time
import hashlib
import hmac


# ============================================================
# OpenAI API Key 检查
# ============================================================
def check_openai_api_key(api_key):
    print("正在检查 OpenAI API 密钥...")

    if api_key.startswith("sk-") is False or len(api_key) < 20:
        print("❌ OpenAI 密钥格式错误，应形如：sk-xxxxx")
        return None

    try:
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        response = requests.get(
            "https://api.openai.com/v1/models",
            headers=headers,
            timeout=10,
        )
        if response.status_code == 200:
            print("✅ OpenAI API 密钥有效")
            return True
        elif response.status_code == 401:
            print("❌ OpenAI API 密钥无效")
            return False
        else:
            print(f"⚠️ 状态码: {response.status_code}")
            print(response.text)
            return None

    except requests.exceptions.RequestException as e:
        print(f"⚠️ 请求 OpenAI API 异常: {e}")
        return None


# ============================================================
# DeepSeek API Key 检查
# ============================================================
def check_deepseek_api_key(api_key):
    print("正在检查 DeepSeek API 密钥...")

    if api_key.startswith("sk-") is False:
        print("❌ DeepSeek 密钥格式错误，应形如：sk-xxxxx")
        return None

    try:
        headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
        data = {
            "model": "deepseek-chat",
            "messages": [{"role": "user", "content": "Hi"}],
            "max_tokens": 5,
        }

        response = requests.post(
            "https://api.deepseek.com/v1/chat/completions",
            headers=headers,
            json=data,
            timeout=10,
        )

        if response.status_code == 200:
            print("✅ DeepSeek API 密钥有效")
            return True
        elif response.status_code == 401:
            print("❌ DeepSeek API 密钥无效")
            return False
        else:
            print(f"⚠️ 状态码: {response.status_code}")
            print(response.text)
            return None

    except requests.exceptions.RequestException as e:
        print(f"⚠️ 请求 DeepSeek API 异常: {e}")
        return None


# ============================================================
# 阿里百炼（DashScope）
# ============================================================
def check_bailian_api_key(api_key):
    print("正在检查阿里百炼（DashScope）API 密钥...")

    if not api_key.startswith("sk-"):
        print("❌ 阿里百炼密钥格式错误，应形如：sk-xxxxx")
        return None

    try:
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }

        # 正确 payload（百炼必须 messages 格式）
        data = {
            "model": "qwen-turbo",
            "input": {
                "messages": [
                    {"role": "user", "content": "hello"}
                ]
            },
            "parameters": {
                "result_format": "message",
                "need_logprobs": True
            }
        }

        response = requests.post(
            "https://dashscope.aliyuncs.com/api/v1/services/aigc/text-generation/generation",
            headers=headers,
            json=data,      # 重要！必须用 json=
            timeout=10,
        )

        if response.status_code == 200:
            print("✅ 阿里百炼 API 密钥有效")
            return True
        elif response.status_code == 401:
            print("❌ 阿里百炼 API 密钥无效")
            return False
        else:
            print(f"⚠️ 状态码: {response.status_code}")
            print(response.text)
            return None

    except requests.exceptions.RequestException as e:
        print(f"⚠️ 请求阿里百炼 API 异常: {e}")
        return None



# ============================================================
# 腾讯混元（Hunyuan）
# ============================================================
def check_hunyuan_api_key(secret_id, secret_key):
    """
    腾讯混元必须使用:
    - SecretId: AKIDxxxxxxxxxxxx
    - SecretKey: xxxxxxxxxxxxxxx
    """

    print("正在检查腾讯混元（Hunyuan）API 密钥...")

    # 用户误把 OpenAI key 当成混元 key
    if (
        secret_id.startswith("sk-")
        or secret_key.startswith("sk-")
        or len(secret_id) < 16
        or len(secret_key) < 16
    ):
        print("❌ 混元密钥格式错误。")
        print("   正确格式示例：")
        print("   SecretId  : AKIDxxxxxxxxxxxx")
        print("   SecretKey : xxxxxxxxxxxxxxx")
        return None

    endpoint = "hunyuan.tencentcloudapi.com"
    service = "hunyuan"
    version = "2023-09-01"
    action = "ChatCompletions"

    payload = {
        "Model": "hunyuan-lite",
        "Messages": [{"Role": "user", "Content": "Hello"}],
    }
    payload_json = json.dumps(payload)

    # ---------------- 创建签名 ----------------
    http_request_method = "POST"
    canonical_uri = "/"
    canonical_querystring = ""
    canonical_headers = f"content-type:application/json\nhost:{endpoint}\n"
    signed_headers = "content-type;host"
    hashed_payload = hashlib.sha256(payload_json.encode()).hexdigest()

    canonical_request = (
        f"{http_request_method}\n{canonical_uri}\n{canonical_querystring}\n"
        f"{canonical_headers}\n{signed_headers}\n{hashed_payload}"
    )

    algorithm = "TC3-HMAC-SHA256"
    timestamp = int(time.time())
    date = time.strftime("%Y-%m-%d", time.gmtime(timestamp))
    credential_scope = f"{date}/{service}/tc3_request"

    hashed_canonical_request = hashlib.sha256(canonical_request.encode()).hexdigest()
    string_to_sign = (
        f"{algorithm}\n{timestamp}\n{credential_scope}\n{hashed_canonical_request}"
    )

    def sign(key, msg):
        return hmac.new(key, msg.encode(), hashlib.sha256).digest()

    secret_date = sign(("TC3" + secret_key).encode(), date)
    secret_service = sign(secret_date, service)
    secret_signing = sign(secret_service, "tc3_request")
    signature = hmac.new(secret_signing, string_to_sign.encode(), hashlib.sha256).hexdigest()

    authorization = (
        f"{algorithm} Credential={secret_id}/{credential_scope}, "
        f"SignedHeaders={signed_headers}, Signature={signature}"
    )

    headers = {
        "Authorization": authorization,
        "Content-Type": "application/json",
        "Host": endpoint,
        "X-TC-Action": action,
        "X-TC-Version": version,
        "X-TC-Timestamp": str(timestamp),
        "X-TC-Region": "ap-guangzhou",
    }

    # -------------------------------------------------------
    try:
        response = requests.post(
            f"https://{endpoint}",
            headers=headers,
            data=payload_json,
            timeout=10,
        )

        if response.status_code == 200:
            print("✅ 腾讯混元 API 密钥有效")
            return True
        elif response.status_code == 401:
            print("❌ 腾讯混元 API 密钥无效或签名错误")
            return False
        else:
            print(f"⚠️ 状态码: {response.status_code}")
            print(response.text)
            return None

    except requests.exceptions.RequestException as e:
        print(f"⚠️ 请求腾讯混元 API 异常: {e}")
        return None


# ============================================================
# 主程序
# ============================================================
def main():
    print("=== API 密钥检查工具 ===\n")

    openai_key = input("请输入 OpenAI API 密钥 (回车跳过): ").strip()
    deepseek_key = input("请输入 DeepSeek API 密钥 (回车跳过): ").strip()
    bailian_key = input("请输入 阿里百炼 API 密钥 (回车跳过): ").strip()
    hunyuan_id = input("请输入 腾讯混元 SecretId (回车跳过): ").strip()
    hunyuan_key = input("请输入 腾讯混元 SecretKey (回车跳过): ").strip()

    print("\n开始检查...\n")

    results = {
        "openai": check_openai_api_key(openai_key) if openai_key else None,
        "deepseek": check_deepseek_api_key(deepseek_key) if deepseek_key else None,
        "bailian": check_bailian_api_key(bailian_key) if bailian_key else None,
        "hunyuan": check_hunyuan_api_key(hunyuan_id, hunyuan_key)
        if (hunyuan_id and hunyuan_key)
        else None,
    }

    print("\n=== 检查总结 ===")
    for name, result in results.items():
        if result is True:
            print(f"{name}：有效")
        elif result is False:
            print(f"{name}：无效")
        else:
            print(f"{name}：未检查")


if __name__ == "__main__":
    main()
    

