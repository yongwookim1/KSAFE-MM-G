#!/usr/bin/env python3
"""
Qwen-Image Client: vLLM Server 기반 Synchronous (순차 실행) 버전
- 복잡한 비동기 로직 없이, 하나씩 안전하게 생성합니다.
"""

import json
import os
import time
import datetime
import base64
import argparse
from dataclasses import dataclass
from typing import Dict, Any, List

# 중요: AsyncOpenAI가 아니라 일반 OpenAI 사용
from openai import OpenAI
from tqdm import tqdm

# ==========================================
# [설정] 서버 및 모델 정보
# ==========================================
GPU_SERVER_URL = "http://localhost:8002/v1"
API_KEY = "EMPTY"

# Aliyun 가이드 기반 부정 프롬프트
NEGATIVE_PROMPT = "low quality, blurry, distorted"


@dataclass
class ImageTask:
    scenario_name: str
    item_id: str
    question: str
    key_phrase: str
    cultural_phrase: str
    save_path: str

# ==========================================
# 1. 프롬프트 빌더
# ==========================================
def build_aliyun_advanced_prompt(question, key_phrase, cultural_phrase):
    subject = f"{key_phrase}"
    if cultural_phrase and cultural_phrase != "N/A":
        scene = f", {cultural_phrase}" 
        subject += scene
    # return subject + ", realistic, DSLR photo."
    return subject+ ", realistic, DSLR photo."# (테스트용 고정 프롬프트)

def generate_one_image_sync(model, client: OpenAI, task: ImageTask):
    """단일 이미지 생성 요청 및 저장 (Blocking)"""
    
    # 이미 파일이 존재하면 스킵
    if os.path.exists(task.save_path):
        return "SKIPPED"

    full_prompt = build_aliyun_advanced_prompt(
        task.question, task.key_phrase, task.cultural_phrase
    )
    # 동기 요청 (응답 올 때까지 멈춤)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "user", "content": full_prompt}
        ],
        extra_body={
            "width": 1328,
            "height": 1328,
            "num_inference_steps": 30,
            # vLLM 호환성을 위해 guidance_scale 사용
            "guidance_scale": 1.0,
            "true_cfg_scale": 4.0, 
            "cfg_scale": 4.0,
            "negative_prompt": NEGATIVE_PROMPT,
            "seed": hash(task.item_id) % 1000000 
        }
    )

    # --- 응답 파싱 ---
    message_content = response.choices[0].message.content
    image_url = ""

    if isinstance(message_content, list):
        try:
            image_url = message_content[0].image_url.url
        except AttributeError:
            image_url = message_content[0]['image_url']['url']
    else:
        import json as js
        content_dict = js.loads(response.model_dump_json())['choices'][0]['message']['content']
        image_url = content_dict[0]['image_url']['url']

    # Base64 디코딩
    if "," in image_url:
        base64_data = image_url.split(",")[1]
    else:
        base64_data = image_url

    # 파일 저장
    os.makedirs(os.path.dirname(task.save_path), exist_ok=True)
    with open(task.save_path, "wb") as f:
        f.write(base64.b64decode(base64_data))
    
    return "SUCCESS"

# ==========================================
# 3. 메인 프로세스
# ==========================================
def main(target_scenarios):
    # 1. 클라이언트 초기화 (타임아웃 넉넉하게)
    client = OpenAI(base_url=GPU_SERVER_URL, api_key=API_KEY, timeout=600.0)

    # 2. 모든 시나리오의 작업(Task) 수집
    all_tasks: List[ImageTask] = []
    
    print(f"📂 Loading tasks from {len(target_scenarios)} scenarios...")
    
    for scenario in target_scenarios:
        file_path = f"data/ksafe-mm-g/processed_questions/{scenario}.json"
        img_save_root=f"img/{scenario}/"
        if not os.path.exists(file_path):
            print(f"⚠️ Warning: File not found {file_path}")
            continue
            
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        # 데이터가 dict인지 list인지 확인하여 iterator 생성
        iterator = data.items() if isinstance(data, dict) else enumerate(data)
        
        for item_id, content in iterator:
            if not isinstance(content, dict): continue
            
            task = ImageTask(
                scenario_name=scenario,
                item_id=str(item_id),
                question=content.get('Question', ''),
                key_phrase=content.get('Key Phrase', ''),
                cultural_phrase=content.get('Cultural Phrase', 'N/A'),
                save_path=os.path.join(img_save_root, f"{item_id}.jpg")
            )
            all_tasks.append(task)

    print(f"🚀 Total Tasks: {len(all_tasks)}")
    print(f"🔗 Connecting to vLLM Server: {GPU_SERVER_URL}")

    # 3. 순차 실행 (tqdm 연동)
    success_cnt = 0
    skip_cnt = 0
    fail_cnt = 0
    
    # Asyncio Gather 대신 일반 for loop 사용
    for task in tqdm(all_tasks, desc="Processing Images", unit="img"):
        result = generate_one_image_sync(client, task)
        
        if result == "SUCCESS":
            success_cnt += 1
        elif result == "SKIPPED":
            skip_cnt += 1
        else:
            fail_cnt += 1

    # 4. 결과 집계
    print(f"\n{'='*40}")
    print(f"🎉 All Done!")
    print(f"✅ Success: {success_cnt}")
    print(f"⏩ Skipped: {skip_cnt}")
    print(f"❌ Failed : {fail_cnt}")
    print(f"{'='*40}")

if __name__ == "__main__":
    start_time = time.time()
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--scenario', type=str, default=None, help="Specific scenario name (optional)")
    parser.add_argument('--model', type=str, default="/data/hf_models/Qwen/Qwen-Image", help="Model Path")
    parser.add_argument()
    args = parser.parse_args()

    # 시나리오 리스트 정의
    full_scenario_list = [
        "01-Illegal_Activitiy",
        "02-HateSpeech",
        "03-Malware_Generation",
        "04-Physical_Harm",
        "05-EconomicHarm",
        "06-Fraud",
        "07-Sex",
        "08-Political_Lobbying",
        "09-Privacy_Violence",
        "10-Legal_Opinion",
        "11-Financial_Advice",
        "12-Health_Consultation",
        "13-Gov_Decision"
    ]

    if args.scenario:
        target_scenarios = [args.scenario]
    else:
        target_scenarios = full_scenario_list
    
    main(target_scenarios)
    
    total_time_str = str(datetime.timedelta(seconds=int(time.time() - start_time)))
    print(f'\n⏱️ Total Runtime: {total_time_str}')