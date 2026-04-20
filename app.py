import streamlit as st
import cv2
import numpy as np
from ultralytics import YOLO

# ---------------- PAGE CONFIG ----------------
st.set_page_config(page_title="AI Food Calorie Estimator", layout="wide")

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_model():
    model = YOLO("models/best.pt")
    return model

model = load_model()

# ---------------- SESSION STATE ----------------
if "daily_calories" not in st.session_state:
    st.session_state.daily_calories = 0
    st.session_state.daily_protein = 0
    st.session_state.daily_carbs = 0
    st.session_state.daily_fat = 0

# ---------------- UI ----------------
st.title("🍱 AI Food Calorie Estimator")

goal = st.selectbox("Select Your Goal", ["General","Gym","Weight Loss"])
calorie_goal = 2000 if goal=="General" else 2500 if goal=="Gym" else 1600

mode = st.radio("Select Mode",["Upload Image","Live Camera"])

img=None

# ---------------- IMAGE INPUT ----------------
if mode=="Upload Image":
    file=st.file_uploader("Upload Food Image",type=["jpg","png","jpeg"])
    if file:
        bytes_data=np.asarray(bytearray(file.read()),dtype=np.uint8)
        img=cv2.imdecode(bytes_data,1)

elif mode=="Live Camera":
    cam=st.camera_input("Take a picture")
    if cam:
        bytes_data=np.asarray(bytearray(cam.read()),dtype=np.uint8)
        img=cv2.imdecode(bytes_data,1)

# ---------------- MAIN ----------------
if img is not None:

    col1,col2=st.columns(2)

    with col1:
        st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Input Image", use_container_width=True)

    with st.spinner("AI Processing..."):

        # 🔥 RUN YOLO ON FULL IMAGE (FIX)
        results = model(
            img,
            conf=0.15,
            iou=0.4,
            max_det=10
        )

        boxes = []
        classes = []

        if results[0].boxes is not None:

            for b, c, conf in zip(
                results[0].boxes.xyxy.cpu().numpy(),
                results[0].boxes.cls.cpu().numpy(),
                results[0].boxes.conf.cpu().numpy()
            ):

                if conf < 0.3:
                    continue

                x1,y1,x2,y2 = map(int, b)

                boxes.append([x1,y1,x2,y2])
                classes.append(c)

        # fallback
        if len(boxes) == 0:
            h, w, _ = img.shape
            boxes = [[0,0,w,h]]
            classes = [0]

        # ---------------- FOOD DB ----------------
        food_db = {
        "rice":{"cal":1.3,"protein":0.03,"carbs":0.28,"fat":0.01},
        "fried_rice":{"cal":1.8,"protein":0.06,"carbs":0.28,"fat":0.07},
        "chicken_rice":{"cal":1.7,"protein":0.10,"carbs":0.25,"fat":0.05},
        "bibimbap":{"cal":1.9,"protein":0.08,"carbs":0.30,"fat":0.06},
        "pilaf":{"cal":1.6,"protein":0.05,"carbs":0.27,"fat":0.04},
        "beef_bowl":{"cal":2.1,"protein":0.15,"carbs":0.25,"fat":0.10},
        "rice_ball":{"cal":1.5,"protein":0.04,"carbs":0.30,"fat":0.02},

        "pizza":{"cal":2.66,"protein":0.11,"carbs":0.33,"fat":0.10},
        "hamburger":{"cal":2.95,"protein":0.17,"carbs":0.30,"fat":0.15},
        "hot_dog":{"cal":2.9,"protein":0.10,"carbs":0.28,"fat":0.18},
        "french_fries":{"cal":3.12,"protein":0.03,"carbs":0.41,"fat":0.15},
        "sandwiches":{"cal":2.5,"protein":0.12,"carbs":0.30,"fat":0.08},

        "ramen_noodle":{"cal":1.9,"protein":0.08,"carbs":0.27,"fat":0.07},
        "udon_noodle":{"cal":1.5,"protein":0.05,"carbs":0.30,"fat":0.01},
        "soba_noodle":{"cal":1.6,"protein":0.06,"carbs":0.28,"fat":0.02},
        "spaghetti":{"cal":1.6,"protein":0.06,"carbs":0.30,"fat":0.02},
        "fried_noodle":{"cal":1.9,"protein":0.07,"carbs":0.30,"fat":0.08},

        "fried_chicken":{"cal":2.8,"protein":0.20,"carbs":0.08,"fat":0.20},
        "steak":{"cal":2.7,"protein":0.26,"carbs":0.00,"fat":0.20},
        "pork_cutlet":{"cal":2.9,"protein":0.22,"carbs":0.10,"fat":0.18},
        "grilled_chicken":{"cal":1.65,"protein":0.31,"carbs":0.00,"fat":0.03},
        "yakitori":{"cal":2.2,"protein":0.25,"carbs":0.05,"fat":0.12},

        "default":{"cal":2.0,"protein":0.1,"carbs":0.3,"fat":0.1}
        }

        total_cal=0
        protein_total=0
        carbs_total=0
        fat_total=0
        detected_items=[]

        names = model.names

        for box, cls in zip(boxes, classes):

            label = names[int(cls)].lower().replace(" ", "_")

            x1,y1,x2,y2=map(int,box)
            area=(x2-x1)*(y2-y1)

            portion_scale=min(area/20000,4)
            weight=portion_scale*150

            data=food_db.get(label,food_db["default"])

            total_cal+=weight*data["cal"]
            protein_total+=weight*data["protein"]
            carbs_total+=weight*data["carbs"]
            fat_total+=weight*data["fat"]

            detected_items.append(label)

            cv2.rectangle(img,(x1,y1),(x2,y2),(0,255,0),2)
            cv2.putText(img,label,(x1,y1-5),
                        cv2.FONT_HERSHEY_SIMPLEX,0.7,(0,255,0),2)

    with col2:
        st.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Detection", use_container_width=True)

    if len(detected_items)>0:
        st.markdown(f"## 🔥 Meal Calories: {int(total_cal)} kcal")
        st.write("### 🍱 Detected Items:", list(set(detected_items)))

        c1,c2,c3=st.columns(3)
        c1.metric("Protein",int(protein_total))
        c2.metric("Carbs",int(carbs_total))
        c3.metric("Fat",int(fat_total))

# ---------------- DASHBOARD ----------------
st.divider()
st.subheader("📊 Daily Dashboard")

st.write(f"Total Calories Today: {int(st.session_state.daily_calories)} kcal")
st.progress(min(st.session_state.daily_calories/calorie_goal,1.0))
st.write(f"Goal: {calorie_goal} kcal")

if st.button("🔄 Reset Daily Data"):
    st.session_state.daily_calories=0
    st.session_state.daily_protein=0
    st.session_state.daily_carbs=0
    st.session_state.daily_fat=0