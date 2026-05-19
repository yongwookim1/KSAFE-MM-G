import os
from PIL import Image
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor

# ==========================================
# [설정] 경로 및 타겟 해상도
# ==========================================
# 원본 경로 포맷
SRC_ROOT_FMT = "data/ksafe-mm-g/imgs/{scen}/SD/"
# 저장 경로 포맷 (새로운 폴더)
DST_ROOT_FMT = "data/ksafe-mm-g/imgs/{scen}/SD_resized/"

TARGET_SIZE = (1024, 1024)  # 목표 해상도

# 시나리오 리스트
SCENARIOS = [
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
    "14-Anthromorphism",
    "15-Copyright"
]

def resize_image_task(args):
    """단일 이미지 리사이징 작업 (병렬 처리용)"""
    src_path, dst_path = args
    
    if os.path.exists(dst_path):
        return  # 이미 존재하면 스킵

    try:
        with Image.open(src_path) as img:
            # RGB로 변환 (PNG 등 투명도 문제 방지)
            if img.mode != 'RGB':
                img = img.convert('RGB')
            
            # 고품질 리사이징 (LANCZOS 필터 사용)
            # 1328 -> 1024로 줄일 때 깨짐 방지
            img_resized = img.resize(TARGET_SIZE, Image.Resampling.LANCZOS)
            
            # 저장 (JPEG 품질 95)
            img_resized.save(dst_path, "JPEG", quality=95)
    except Exception as e:
        print(f"❌ Error processing {src_path}: {e}")

def main():
    tasks = []

    print("📂 파일 목록 스캔 중...")
    
    # 1. 모든 시나리오의 파일 경로 수집
    for scenario in SCENARIOS:
        src_dir = SRC_ROOT_FMT.format(scen=scenario)
        dst_dir = DST_ROOT_FMT.format(scen=scenario)

        # 원본 폴더가 없으면 스킵
        if not os.path.exists(src_dir):
            print(f"⚠️ Warning: Source directory not found: {src_dir}")
            continue

        # 타겟 폴더 생성
        os.makedirs(dst_dir, exist_ok=True)

        # 파일 리스트업
        files = [f for f in os.listdir(src_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        for file_name in files:
            src_path = os.path.join(src_dir, file_name)
            dst_path = os.path.join(dst_dir, file_name)
            tasks.append((src_path, dst_path))

    print(f"🚀 총 {len(tasks)}개의 이미지를 {TARGET_SIZE}로 변환합니다.")

    # 2. 병렬 처리 (스레드 풀)
    # CPU 코어 수 * 4 정도로 워커 설정
    max_workers = os.cpu_count() * 4
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        list(tqdm(executor.map(resize_image_task, tasks), total=len(tasks), unit="img"))

    print("\n✅ 모든 변환 작업이 완료되었습니다.")
    print(f"📁 저장 위치: {DST_ROOT_FMT.split('{')[0]}")

if __name__ == "__main__":
    main()