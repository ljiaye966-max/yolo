from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from core.config import get_settings
from core.schemas import Detection
from services.database_service import EventStore
from services.inference_service import InferenceService
from services.llm_service import generate_llm_report
from services.safety_service import SafetyRuleEngine

try:
    from streamlit_webrtc import WebRtcMode, webrtc_streamer
    from services.camera_service import PPEVideoProcessor
    CAMERA_SUPPORT = True
except ImportError:
    CAMERA_SUPPORT = False


@st.cache_resource(show_spinner=False)
def get_inference_service(model_path: str, confidence: float, iou: float, imgsz: int, class_confidence: tuple[tuple[str, float], ...]) -> InferenceService:
    """Load one YOLO model per model/config combination, not once per rerun."""
    return InferenceService(Path(model_path), confidence, iou, dict(class_confidence), imgsz)


def main() -> int:
    settings = get_settings(); settings.ensure_directories(); st.set_page_config(page_title="宸ュ湴 PPE 鏅鸿兘鐩戞帶", layout="wide"); st.title("宸ュ湴瀹夊叏鐢熶骇鏅鸿兘鐩戞帶绯荤粺"); st.caption("鏁欏/鍘熷瀷绯荤粺锛氭墍鏈夊憡璀﹀潎涓虹枒浼艰繚瑙勶紝蹇呴』浜哄伐澶嶆牳銆?)
    store = EventStore(settings.database_path); tabs = st.tabs(["鍥剧墖妫€娴?, "鎽勫儚澶寸洃鎺?, "鍘嗗彶浜嬩欢", "鏁版嵁璐ㄩ噺", "缁撴瀯鍖栨姤鍛?])
    with tabs[0]:
        uploaded = st.file_uploader("涓婁紶鍥剧墖", type=["jpg", "jpeg", "png", "bmp"])
        if uploaded:
            st.image(uploaded, caption="鍘熷鍥剧墖", use_container_width=True)
            if st.button("杩愯鍥剧墖妫€娴?):
                input_dir = settings.runs_dir / "web_inputs"; input_dir.mkdir(parents=True, exist_ok=True)
                input_path = input_dir / uploaded.name; input_path.write_bytes(uploaded.getvalue())
                if not settings.model_path.exists():
                    st.warning(f"鏈壘鍒版ā鍨嬫潈閲嶏細{settings.model_path}銆傝鍏堝畬鎴愯缁冿紝鎴栦慨鏀?configs/default.yaml銆?)
                else:
                    with st.spinner("姝ｅ湪鎺ㄧ悊..."):
                        class_confidence = tuple(sorted((str(k), float(v)) for k, v in settings.model.get("class_confidence", {}).items()))
                        service = get_inference_service(str(settings.model_path.resolve()), settings.model.get("conf", 0.10), settings.model.get("iou", 0.45), int(settings.model.get("inference_imgsz", 960)), class_confidence)
                        results = service.predict(input_path, input_dir / f"{input_path.stem}_annotated.jpg")
                    if results and results[0].get("annotated_path"):
                        st.image(results[0]["annotated_path"], caption="妫€娴嬬粨鏋?, use_container_width=True)
                    detections = [Detection(d["class_name"], d["confidence"], tuple(d["bbox"])) for d in (results[0]["detections"] if results else [])]
                    st.dataframe([d.as_dict() for d in detections], use_container_width=True)
                    events = SafetyRuleEngine(
                        settings.rules.get("min_confidence", 0.35),
                        min_consecutive_frames=1,
                        cooldown_seconds=0,
                        infer_missing_helmet_requires_vest=settings.rules.get("infer_missing_helmet_requires_vest", True),
                        missing_helmet_min_person_height_px=settings.rules.get("missing_helmet_min_person_height_px", 80),
                        helmet_upper_zone=settings.rules.get("helmet_upper_zone", 0.45),
                        class_min_confidence=settings.model.get("class_confidence", {}),
                    ).evaluate(detections, str(input_path), results[0].get("annotated_path") if results else None)
                    for event in events:
                        event.id = store.add(event)
                    if events: st.warning(f"鐢熸垚 {len(events)} 鏉＄枒浼间簨浠讹紝鐘舵€佷负 needs_human_review銆?)
                    else: st.success("鏈紶鍥剧墖娌℃湁鐢熸垚鐤戜技浜嬩欢锛涜繖涓嶇瓑浜庣幇鍦轰竴瀹氫笉瀛樺湪椋庨櫓銆?)
    with tabs[1]:
        st.subheader("瀹炴椂鎽勫儚澶存娴?)
        st.caption("娴忚鍣ㄤ細璇锋眰鎽勫儚澶存潈闄愶紱妫€娴嬩簨浠朵細鎸夎繛缁抚瑙勫垯鍐欏叆鍘嗗彶浜嬩欢銆傚浘鐗囦笂浼犲姛鑳戒粛鍦ㄢ€滃浘鐗囨娴嬧€濇爣绛句腑銆?)
        if not CAMERA_SUPPORT:
            st.error("鎽勫儚澶翠緷璧栧皻鏈畨瑁呫€傝鍦ㄥ綋鍓?py310_env 鐜鎵ц锛歱ip install -r requirements.txt锛岀劧鍚庨噸鍚?Streamlit銆?)
        elif not settings.model_path.exists():
            st.warning(f"鏈壘鍒版ā鍨嬫潈閲嶏細{settings.model_path}銆傝鍏堝畬鎴愯缁冿紝鎴栦慨鏀?configs/default.yaml銆?)
        else:
            class_confidence = tuple(sorted((str(k), float(v)) for k, v in settings.model.get("class_confidence", {}).items()))
            service = get_inference_service(str(settings.model_path.resolve()), settings.model.get("conf", 0.10), settings.model.get("iou", 0.45), int(settings.model.get("camera_imgsz", 640)), class_confidence)
            rule_kwargs = {
                "min_confidence": settings.rules.get("min_confidence", 0.35),
                "infer_missing_helmet_requires_vest": settings.rules.get("infer_missing_helmet_requires_vest", True),
                "missing_helmet_min_person_height_px": settings.rules.get("missing_helmet_min_person_height_px", 80),
                "helmet_upper_zone": settings.rules.get("helmet_upper_zone", 0.45),
                "class_min_confidence": settings.model.get("class_confidence", {}),
            }
            ctx = webrtc_streamer(
                key="ppe-live-camera",
                mode=WebRtcMode.SENDRECV,
                video_processor_factory=lambda: PPEVideoProcessor(service, store, settings.runs_dir / "camera_events", rule_kwargs),
                media_stream_constraints={"video": True, "audio": False},
                async_processing=True,
            )
            if ctx.video_processor:
                snapshot = ctx.video_processor.snapshot()
                st.metric("宸茶褰曟憚鍍忓ご鐤戜技浜嬩欢", snapshot["event_count"])
                if snapshot["error"]:
                    st.error(f"鎽勫儚澶存帹鐞嗛敊璇細{snapshot['error']}")
                elif snapshot["detections"]:
                    st.dataframe(snapshot["detections"], use_container_width=True)
                else:
                    st.info("鎽勫儚澶村凡杩炴帴锛岀瓑寰呮娴嬬粨鏋溿€?)
    with tabs[2]:
        events = store.list(200); st.metric("宸茶褰曚簨浠?, len(events)); st.dataframe(events, use_container_width=True) if events else st.info("鏆傛棤浜嬩欢銆?); st.download_button("涓嬭浇 CSV", store.export_csv(), "events.csv", "text/csv")
    with tabs[3]:
        report_path = settings.report_dir / "dataset_quality.json"; st.json(json.loads(report_path.read_text(encoding="utf-8"))) if report_path.exists() else st.info("璇峰厛杩愯 scripts/validate_dataset.py銆?)
    with tabs[4]:
        data = {"event_summary": store.count_by_type(), "events": store.list(200)}
        if st.button("鐢熸垚瀹夊叏鍒嗘瀽鎽樿"):
            result = generate_llm_report(data); st.write(result["text"]); st.caption(f"妯″紡锛歿result['mode']}锛涗粎鍩轰簬缁撴瀯鍖栦簨浠讹紝涓嶆帹鏂簨鏁呭師鍥犳垨浜哄憳韬唤銆?)
    return 0


if __name__ == "__main__": raise SystemExit(main())
# TODO(ui): 摄像头断流后自动重连，并在页面上提示重连状态
