import os
import time
import tempfile
import hashlib
import numpy as np
import streamlit as st
from PIL import Image

from config import *
from models.cnn_feature import extract_feature
from retrieval.search import search
from security.enhanced_security import (
    secure_transform_enhanced,
    randomized_topk,
)

st.set_page_config(page_title="密文图像检索系统", layout="wide")
st.title("云环境下隐私保护的密文图像检索系统")

@st.cache_data
def load_database():
    features = np.load(FEATURE_FILE)
    names = np.load(NAME_FILE)
    key = np.load(KEY_FILE)
    key_inv_T = np.linalg.inv(key).T

    perm = None
    if ENABLE_PERMUTATION and os.path.exists(PERM_FILE):
        perm = np.load(PERM_FILE)

    return features, names, key, key_inv_T, perm

db_features, db_names, R_key, R_key_inv_T, perm = load_database()

# ========= 工具函数 =========

def find_image_path_by_name(query_name):
    if "_" not in query_name:
        return None
    cls = query_name.split("_")[0]
    return f"dataset/images/{cls}/{query_name}.jpg"

def save_uploaded_image(uploaded_file):
    """保持原始二进制，避免重新压缩"""
    suffix = os.path.splitext(uploaded_file.name)[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(uploaded_file.getbuffer())
        return tmp.name

def file_md5(path):
    md5 = hashlib.md5()
    with open(path, "rb") as f:
        md5.update(f.read())
    return md5.hexdigest()

# ========= UI =========

mode = st.radio("查询方式", ["上传图片检索", "输入名称检索"], horizontal=True)

img_path = None
query_name = None

if mode == "上传图片检索":
    file = st.file_uploader("上传图片", type=["jpg", "png", "jpeg"])
    if file:
        img_path = save_uploaded_image(file)
        st.image(img_path, width=250)

else:
    query_name = st.text_input("输入图片名", "buildings_1")
    if query_name:
        img_path = find_image_path_by_name(query_name)
        if img_path and os.path.exists(img_path):
            st.image(img_path, width=250)

search_btn = st.button("开始检索")

# ========= 检索 =========

if search_btn:

    if img_path is None or not os.path.exists(img_path):
        st.error("图片不存在")
    else:

        # ===== 原图匹配（用于上传模式）=====
        exact_match = None
        if mode == "上传图片检索":
            query_md5 = file_md5(img_path)
            for p in db_names:
                if file_md5(p) == query_md5:
                    exact_match = p
                    break

        with st.spinner("检索中..."):
            t0 = time.time()
            query_feat = extract_feature(img_path)
            t1 = time.time()

            query_feat_enc = secure_transform_enhanced(
                feature=query_feat,
                M_inv_T=R_key_inv_T,
                perm=perm,
                noise_sigma=0.0,
            )
            t2 = time.time()

            idx = list(search(query_feat_enc, db_features, TOP_K))
            t3 = time.time()

        # ===== 时间 =====
        c1, c2, c3 = st.columns(3)
        c1.metric("特征提取", f"{(t1-t0)*1000:.2f} ms")
        c2.metric("密文变换", f"{(t2-t1)*1000:.2f} ms")
        c3.metric("云端检索", f"{(t3-t2)*1000:.2f} ms")

        # ===== 推断类别（上传模式）=====
        query_label = None
        if mode == "输入名称检索":
            query_label = query_name.split("_")[0]
        else:
            top1 = db_names[idx[0]]
            query_label = os.path.basename(top1).split("_")[0]

        # ===== 展示 =====
        st.subheader("Top-K结果")
        cols = st.columns(5)

        for i, index in enumerate(idx):
            path = db_names[index]
            label = os.path.basename(path).split("_")[0]

            vec_q = query_feat_enc.flatten()
            vec_r = db_features[index].flatten()
            score = float(np.dot(vec_q, vec_r))
            sim = max(0, min(100, (score+1)*100))

            with cols[i % 5]:
                st.image(path)

                if exact_match and path == exact_match:
                    tag = "原图"
                elif label == query_label:
                    tag = "同类"
                else:
                    tag = "其他类"

                st.write(f"Top {i+1}")
                st.write(f"类型：{tag}")
                st.write(f"相似度：{sim:.2f}%")