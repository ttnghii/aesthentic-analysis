import streamlit as st
import pandas as pd
from log_config import get_logger
from utils import load_image_from_streamlit, convert_to_rgb, standardize_image_size
from vision_engine import AestheticAnalyzer, compare_metrics, get_aesthetic_prescription, calculate_similarity


logger = get_logger(__name__)

# Set page config
st.set_page_config(page_title="Aesthetic Analysis", layout="wide")

st.title("Aesthetic Analysis & Recommendation MVP")

st.sidebar.markdown("""
### Hướng dẫn chụp ảnh chuẩn
1. **Ánh sáng**: Đảm bảo đầy đủ ánh sáng và ánh sáng chiếu thẳng vào mặt. Tránh đổ bóng cục bộ.
2. **Góc chụp**: Chụp thẳng chính diện, thả lỏng cơ mặt, mở mắt tự nhiên.
3. **Ảnh mộc**: Không sử dụng bất kỳ filter làm đẹp hay lớp trang điểm quá dày.
4. **Cùng tỷ lệ**: Cố gắng giữ khoảng cách từ camera đến khuôn mặt tương đương giữa các lần chụp để có kết quả chính xác nhất.
""")

st.write("Tải ảnh chân dung qua các khoảng thời gian khác nhau để phân tích tốc độ lão hóa và đưa ra lời khuyên chăm sóc phù hợp.")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Ảnh Quá Khứ")
    past_file = st.file_uploader("Tải lên ảnh quá khứ", type=["jpg", "jpeg", "png", "webp"])
    if past_file is not None:
        st.image(past_file, width=150, caption="Bản xem trước")

with col2:
    st.subheader("Ảnh Hiện Tại")
    current_file = st.file_uploader("Tải lên ảnh hiện tại", type=["jpg", "jpeg", "png", "webp"])
    if current_file is not None:
        st.image(current_file, width=150, caption="Bản xem trước")

if past_file is not None and current_file is not None:
    if st.button("Bắt đầu Phân Tích", type="primary", use_container_width=True):
        logger.info(
            "Analysis requested for files: past=%s current=%s",
            getattr(past_file, "name", "<unknown>"),
            getattr(current_file, "name", "<unknown>"),
        )
        with st.spinner("Đang nhận diện khuôn mặt..."):
            try:
                past_img_bgr = load_image_from_streamlit(past_file)
                current_img_bgr = load_image_from_streamlit(current_file)

                if past_img_bgr is None or current_img_bgr is None:
                    logger.error("Image loading failed for one or both uploaded files")
                    st.error("Không thể đọc một trong hai ảnh tải lên. Vui lòng kiểm tra lại định dạng hoặc thử ảnh khác.")
                else:
                    analyzer = AestheticAnalyzer()

                    # Standardize images to identical dimensions so Streamlit columns align perfectly
                    past_img_bgr = standardize_image_size(past_img_bgr, target_size=(800, 800))
                    current_img_bgr = standardize_image_size(current_img_bgr, target_size=(800, 800))

                    if past_img_bgr is None or current_img_bgr is None:
                        logger.error("Image standardization failed for one or both images")
                        st.error("Không thể chuẩn hóa kích thước ảnh để phân tích. Vui lòng thử lại với ảnh khác.")
                    else:
                        # Analyze past
                        past_ann, past_metrics = analyzer.analyze_face(past_img_bgr)
                        # Analyze current
                        curr_ann, curr_metrics = analyzer.analyze_face(current_img_bgr)

                        if past_ann is None or curr_ann is None or "error" in past_metrics or "error" in curr_metrics:
                            error_messages = [metrics.get("error") for metrics in (past_metrics, curr_metrics) if "error" in metrics]
                            logger.warning("Analysis failed with errors: %s", error_messages)
                            if any(message and "DeepFace" in message for message in error_messages):
                                st.error(error_messages[0])
                            else:
                                st.error("Hệ thống không thể phát hiện rõ khuôn mặt trong ảnh. Vui lòng thử ảnh chụp chính diện khác.")
                        else:
                            logger.info("Image analysis completed successfully")
                            st.success("Đã xử lý xong!")

                            st.markdown("---")
                            st.markdown("### So sánh Khuôn Mặt")
                            res_col1, res_col2 = st.columns(2)
                            with res_col1:
                                st.image(convert_to_rgb(past_ann), caption="Quá khứ (Đã khoanh vùng phân tích)", use_container_width=True)
                            with res_col2:
                                st.image(convert_to_rgb(curr_ann), caption="Hiện tại (Đã khoanh vùng phân tích)", use_container_width=True)

                            st.markdown("---")
                            st.markdown("### Phân Tích Độ Tương Đồng Khuôn Mặt")
                            sim_score, feature_diffs = calculate_similarity(past_metrics, curr_metrics)

                            if sim_score > 80:
                                st.success(f"**Độ tương đồng: {sim_score:.2f}%** - Cùng một người.")
                            elif sim_score > 70 and sim_score <= 80:
                                st.warning(f"**Độ tương đồng: {sim_score:.2f}%** - Cảnh báo: Hình thể khuôn mặt khác biệt đáng kể. Vui lòng đảm bảo góc chụp và khoảng cách chuẩn xác, hoặc có thể đây không phải là cùng một người.")
                            else:
                                st.warning(f"**Độ tương đồng: {sim_score:.2f}%** - Cảnh báo: Đây không phải là cùng một người.")
                                st.stop()

                            # Structural feature table
                            st.markdown("#### Sự Thay Đổi Đặc Điểm Hình Học Khuôn Mặt")
                            st.info(" **Giải thích:** Điểm tương đồng hiện được tính chủ yếu từ embedding của `DeepFace`, còn bảng dưới đây giúp theo dõi các đặc điểm hình học tổng quát như tỷ lệ khung mặt, vị trí khuôn mặt trong ảnh và mức độ ổn định bố cục giữa hai lần chụp.")
                            struct_data = []
                            for feature_name, data in feature_diffs.items():
                                struct_data.append({
                                    "Đặc điểm": feature_name.replace("_", " ").title(),
                                    "Tỷ lệ (Quá khứ)": f"{data['past']:.4f}",
                                    "Tỷ lệ (Hiện tại)": f"{data['current']:.4f}",
                                    "Chênh lệch (%)": f"{data['diff_percent']:+.2f}%"
                                })
                            st.dataframe(pd.DataFrame(struct_data), use_container_width=True)

                            st.markdown("---")
                            st.markdown("### Bảng Chỉ Số Tình Trạng Da")
                            st.info(" **Giải thích:** \n- Hệ số càng cao cảnh báo mật độ chi tiết trên da (như vùng nếp nhăn, rãnh, sần sùi) càng nhiều.\n- Tỷ lệ biến đổi (+) màu đỏ nghĩa là dấu hiệu lão hóa tăng, và chiều hướng âm (-) màu xanh báo hiệu làn da đã láng mịn hơn đáng kể.")
                            changes_dict = compare_metrics(past_metrics, curr_metrics)

                            # Create dataframe for scorecard
                            df_data = []
                            for feature, data in changes_dict.items():

                                df_data.append({
                                    "Chỉ số phần tích": {
                                        "wrinkle_density": "Mật độ nếp nhăn (Forehead & Crow's feet)",
                                        "skin_texture_variance": "Độ sần/Kết cấu da (Cheek)",
                                        "skin_tone_variance": "Độ lệch màu da (Cheek)",
                                        "brightness_score": "Độ sáng trung bình vùng da",
                                    }.get(feature, feature.replace("_", " ").title()),
                                    "Chỉ số (Quá khứ)": f"{data['past']:.5f}",
                                    "Chỉ số (Hiện tại)": f"{data['current']:.5f}",
                                    "Tỷ lệ biến đổi (%)": f"{data['change_percent']:+.2f}%"
                                })
                            st.dataframe(pd.DataFrame(df_data), use_container_width=True)

                            st.markdown("---")
                            st.markdown("### Phác đồ chăm sóc")
                            st.markdown("> **Chú thích mức độ:**\n> - 🔴 **Nghiêm trọng**: Tình trạng da bị lão hóa rõ rệt, cần các can thiệp sâu (retinol, chemical peel) hoặc Treatment khoa học.\n> - 🟠 **Cần chú ý**: Bắt đầu manh nha các nếp nhăn tĩnh/da sần, cần tối ưu hóa quy trình Skincare cơ bản để ngăn ngừa.\n> - 🟢 **Tốt**: Làn da duy trì sức khỏe tốt, tiếp tục thói quen hiện tại!")

                            prescriptions = get_aesthetic_prescription(changes_dict)

                            for p in prescriptions:
                                severity_color = "🔴" if p["severity"] == "High" else ("🟠" if p["severity"] == "Medium" else "🟢")
                                st.markdown(f"#### {severity_color} {p['issue']}")
                                st.info(f"**Lời khuyên từ chuyên gia:**\n\n{p['recommendation']}\n\n📄 *Nguồn tài liệu y khoa tham khảo:* {p.get('source', 'Tổng hợp chuyên ngành da liễu.')}")
            except Exception:
                logger.exception("Unexpected error during Streamlit analysis flow")
                st.error("Có lỗi nội bộ trong quá trình phân tích. Hãy kiểm tra log hệ thống để xem chi tiết và thử lại.")
