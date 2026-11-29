from __future__ import annotations
import time
from collections import Counter
from io import BytesIO
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import requests
from bs4 import BeautifulSoup
from PIL import Image, ImageOps, UnidentifiedImageError
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from pmco_core_v2 import extract_features, map_music_profile, plan_record, build_music_prompt
# ==========================================================
MODE = "scene"  # "scene" = 사진 종류별 수량 / "music" = 예측 음악 장르별 수량

SCENE_QUOTAS = {
    "city": 30,
    "sports": 30,
    "festival": 30,
}

SCENE_SEARCHES = {
    "city": ["city skyline photograph", "urban street photograph", "night city skyline"],
    "sports": ["football match photograph", "running competition photograph", "basketball game photograph"],
    "festival": ["festival crowd photograph", "street parade photograph", "concert audience photograph"],
}

MUSIC_GENRE_QUOTAS = {
    "ambient / minimalist": 8,
    "acoustic / cinematic": 8,
    "cinematic / energetic": 8,
}

INPUT_CSV = Path("pmco_evaluation_combined_v3.csv")
OUT_DIR = Path("results_v4")
MAX_DOWNLOAD_ATTEMPTS = 120     # 후보 이미지 다운로드 최대 횟수 (서버 과부하 방지)
MAX_PAGES_PER_QUERY = 3         # 검색어당 검색결과 페이지 최대 3개
SEARCH_PAGE_SIZE = 40
REQUEST_DELAY_SECONDS = 1.2    # 다운로드 요청 간 최소 간격
THUMB_WIDTH = 500              # Wikimedia 표준 썸네일 너비
BYTE_LIMIT = 6_000_000
# ==========================================================
API = "https://commons.wikimedia.org/w/api.php"
USER_AGENT = "PMCO-KNU-Research/0.4 (https://github.com/wkwkwwk0712-debug/kkyu-repo)"
ALLOWED_IMAGE_HOSTS = {"upload.wikimedia.org", "thumb.wikimedia.org"}
EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")
Image.MAX_IMAGE_PIXELS = 25_000_000


def create_session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": USER_AGENT})
    retry = Retry(
        total=2,
        backoff_factor=1.5,
        status_forcelist=[500, 502, 503, 504],
        allowed_methods=["GET"],
        respect_retry_after_header=True,
    )
    s.mount("https://", HTTPAdapter(max_retries=retry))
    return s


def file_candidates(s: requests.Session, query: str):
    """Search Commons file namespace (6), obtaining thumbnail URLs + attribution."""
    base = {
        "action": "query", "format": "json", "generator": "search",
        "gsrsearch": query, "gsrnamespace": 6, "gsrlimit": SEARCH_PAGE_SIZE,
        "prop": "imageinfo", "iiprop": "url|extmetadata", "iiurlwidth": THUMB_WIDTH,
        "maxlag": 5,
    }
    continuation = {}
    for _ in range(MAX_PAGES_PER_QUERY):
        res = s.get(API, params={**base, **continuation}, timeout=(10, 35))
        if res.status_code == 429:
            raise RuntimeError("Wikimedia API 요청 제한(429). 실행을 중단하고 나중에 재시도하세요.")
        res.raise_for_status()
        payload = res.json()
        if "error" in payload:
            raise RuntimeError(f"Wikimedia API 응답 오류: {payload['error']}")
        pages = list(payload.get("query", {}).get("pages", {}).values())

        for page in sorted(pages, key=lambda p: p.get("index", 99999)):
            title = str(page.get("title", ""))
            if not title.lower().endswith(EXTENSIONS):
                continue
            info = (page.get("imageinfo") or [{}])[0]
            url = info.get("thumburl")
            if not url:
                continue
            meta = info.get("extmetadata") or {}
            artist_html = (meta.get("Artist") or {}).get("value", "")
            yield {
                "filename": "Commons:" + title,
                "source_url": str(url),
                "source_page": str(info.get("descriptionurl", "")),
                "artist": BeautifulSoup(artist_html, "html.parser").get_text(" ", strip=True),
                "license": str((meta.get("LicenseShortName") or {}).get("value", "")),
                "search_query": query,
            }
        continuation = payload.get("continue") or {}
        if not continuation:
            break
        time.sleep(REQUEST_DELAY_SECONDS)


def download_photo(s: requests.Session, url: str) -> Image.Image:
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname not in ALLOWED_IMAGE_HOSTS:
        raise ValueError(f"예상하지 못한 이미지 도메인: {parsed.hostname}")
    with s.get(url, timeout=(10, 30), stream=True) as response:
        if response.status_code == 429:
            raise RuntimeError("Wikimedia 썸네일 서버 요청 제한(429). 나중에 재시도하세요.")
        response.raise_for_status()
        final = urlparse(response.url)
        if final.scheme != "https" or final.hostname not in ALLOWED_IMAGE_HOSTS:
            raise ValueError(f"최종 응답의 도메인이 허용 목록에 없음: {final.hostname}")
        content_type = response.headers.get("Content-Type", "").lower()
        if content_type and not content_type.startswith("image/"):
            raise ValueError(f"이미지가 아닌 응답: {content_type}")
        data = bytearray()
        for chunk in response.iter_content(chunk_size=65_536):
            if not chunk:
                continue
            data.extend(chunk)
            if len(data) > BYTE_LIMIT:
                raise ValueError("썸네일 크기 6MB 제한 초과")
    with Image.open(BytesIO(data)) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


def save_results(existing: pd.DataFrame, records: list[dict], log: list[dict]) -> None:
    """Incremental checkpoints; always preserve INPUT_CSV unchanged."""
    OUT_DIR.mkdir(exist_ok=True)
    pd.DataFrame(log, columns=["filename", "scene_candidate", "query", "status", "reason"]).to_csv(
        OUT_DIR / "pmco_diverse_crawl_log_v4.csv", index=False, encoding="utf-8-sig"
    )
    if not records:
        return
    new = pd.DataFrame(records)
    new.to_csv(OUT_DIR / "pmco_diverse_new_v4.csv", index=False, encoding="utf-8-sig")
    meta_cols = ["filename", "scene_candidate", "search_query", "source_page", "source_url", "artist", "license"]
    new.reindex(columns=meta_cols).to_csv(
        OUT_DIR / "pmco_diverse_metadata_v4.csv", index=False, encoding="utf-8-sig"
    )
    combined = pd.concat([existing, new], ignore_index=True)
    if "weight_profile" not in combined.columns:
        combined["weight_profile"] = "baseline"
    combined["weight_profile"] = combined["weight_profile"].fillna("baseline")
    combined = combined.drop_duplicates(subset=["filename", "weight_profile"], keep="first")
    combined.to_csv(OUT_DIR / "pmco_evaluation_combined_v4.csv", index=False, encoding="utf-8-sig")


def main():
    if MODE not in {"scene", "music"}:
        raise ValueError('MODE는 "scene" 또는 "music"이어야 합니다.')
    if not INPUT_CSV.exists():
        raise FileNotFoundError(
            f"{INPUT_CSV} 파일이 없습니다. 기존 106장 통합 CSV를 이 스크립트와 같은 폴더에 두세요."
        )
    existing = pd.read_csv(INPUT_CSV, encoding="utf-8-sig")
    if "filename" not in existing.columns:
        raise ValueError("기존 CSV에 filename 컬럼이 없습니다.")
    if "weight_profile" not in existing.columns:
        existing["weight_profile"] = "baseline"
    seen = set(existing["filename"].astype(str))
    attempted = set()
    attempts = 0
    scene_counts, genre_counts = Counter(), Counter()
    records, logs = [], []


    new_path = OUT_DIR / "pmco_diverse_new_v4.csv"
    log_path = OUT_DIR / "pmco_diverse_crawl_log_v4.csv"
    if new_path.exists():
        prior = pd.read_csv(new_path, encoding="utf-8-sig")
        if not prior.empty:
            records = prior.to_dict("records")
            seen.update(prior["filename"].astype(str))
            if "scene_candidate" in prior.columns:
                scene_counts.update(prior["scene_candidate"].dropna().astype(str))
            if "genre" in prior.columns:
                genre_counts.update(prior["genre"].dropna().astype(str))
            print(f"기존 v4 분석 {len(records)}장을 불러와 이어서 실행합니다.")
    if log_path.exists():
        prior_logs = pd.read_csv(log_path, encoding="utf-8-sig")
        logs = prior_logs.to_dict("records")
        if "filename" in prior_logs.columns:
            attempted.update(prior_logs["filename"].dropna().astype(str))
    target_genres = MUSIC_GENRE_QUOTAS if MODE == "music" else {}
    target_scenes = SCENE_QUOTAS if MODE == "scene" else {}

    print(f"PMCO v4 실행 | 모드: {MODE} | 원본 데이터 {len(existing)}행")
    print(f"목표 장수: {sum(target_scenes.values()) if MODE == 'scene' else sum(target_genres.values())}")
    print("검색 결과의 장면 분류는 잠정적입니다. 실제 이미지를 반드시 검토하세요.")
    s = create_session()
    try:
        for scene, queries in SCENE_SEARCHES.items():
            if MODE == "scene" and scene not in SCENE_QUOTAS:
                continue
            for query in queries:
                if MODE == "scene" and scene_counts[scene] >= target_scenes[scene]:
                    break
                if MODE == "music" and all(genre_counts[g] >= n for g, n in target_genres.items()):
                    break
                if attempts >= MAX_DOWNLOAD_ATTEMPTS:
                    break
                print(f"\n[{scene}] 후보 검색: {query}")
                for cand in file_candidates(s, query):
                    if MODE == "scene" and scene_counts[scene] >= target_scenes[scene]:
                        break
                    if MODE == "music" and all(genre_counts[g] >= n for g, n in target_genres.items()):
                        break
                    if attempts >= MAX_DOWNLOAD_ATTEMPTS:
                        break
                    filename = cand["filename"]
                    if filename in seen or filename in attempted:
                        continue
                    attempted.add(filename)
                    attempts += 1
                    try:
                        photo = download_photo(s, cand["source_url"])
                        features = extract_features(photo)
                        music = map_music_profile(features, profile="baseline")
                        if MODE == "music":
                            genre_limit = target_genres.get(music.genre, 0)
                            if genre_counts[music.genre] >= genre_limit:
                                logs.append({"filename": filename, "scene_candidate": scene, "query": query,
                                             "status": "skipped_genre_quota", "reason": music.genre})
                                continue
                        row = plan_record(filename, features, music)
                        row.update({
                            "prompt": build_music_prompt(music),
                            "weight_profile": "baseline", "source": "Wikimedia Commons",
                            "category": f"search:{scene}", "scene_candidate": scene,
                            "search_query": query, "source_page": cand["source_page"],
                            "source_url": cand["source_url"], "artist": cand["artist"],
                            "license": cand["license"],
                            "human_energy_1to5": pd.NA, "human_calmness_1to5": pd.NA,
                            "human_valence_1to5": pd.NA, "human_music_fit_1to5": pd.NA,
                            "notes": "",
                        })
                        records.append(row)
                        seen.add(filename)
                        scene_counts[scene] += 1
                        genre_counts[music.genre] += 1
                        print(f"  성공 {len(records):02d}장 | 장면후보={scene} | 장르={music.genre} | {filename[:80]}")
                        save_results(existing, records, logs)
                    except (requests.RequestException, OSError, ValueError, UnidentifiedImageError) as exc:
                        logs.append({"filename": filename, "scene_candidate": scene, "query": query,
                                     "status": "failed", "reason": str(exc)[:240]})
                        print(f"  실패: {filename[:65]} | {str(exc)[:100]}")
                    finally:
                        time.sleep(REQUEST_DELAY_SECONDS)
                time.sleep(REQUEST_DELAY_SECONDS)
            if attempts >= MAX_DOWNLOAD_ATTEMPTS:
                print("안전한 요청 수 제한에 도달하여 수집을 마칩니다.")
                break
    except RuntimeError as exc:
        print(f"\n중단: {exc}")
    except requests.RequestException as exc:
        print(f"\nAPI 네트워크 오류: {exc}")
    finally:
        save_results(existing, records, logs)
        print("\n==== 결과 요약 ====")
        print("추가 이미지:", len(records), "| 다운로드 시도:", attempts)
        print("장면 후보별:", dict(scene_counts))
        print("PMCO 예측 음악 장르별:", dict(genre_counts))
        print("저장 폴더:", OUT_DIR.resolve())
        if records:
            print("기존 원본은 그대로 보존됩니다:", INPUT_CSV)
        else:
            print("신규 이미지가 0장이라 통합 CSV는 새로 저장하지 않았습니다.")
        print("※ 수량 부족 시 검색 결과/중복/요청 제한 또는 장르 편향을 확인하세요.")


if __name__ == "__main__":
    main()
