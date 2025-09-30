import pandas as pd
import torch
import re
from sentence_transformers import SentenceTransformer, util

# === Load and initialize model ===
def load_semantic_model():
    return SentenceTransformer("all-MiniLM-L6-v2", trust_remote_code=True)

semantic_model = load_semantic_model()

# === Load and prepare course data ===
courses_df = pd.read_excel("NOVA_BA_Program_2024_25_Courses.xlsx")

# Rename columns to standardize
courses_df.rename(columns={"Business Analytics": "Type", "Period": "Trimester"}, inplace=True)

# Fill missing values
for col in ["Course Name", "Description", "Type", "Trimester", "Professor"]:
    if col in courses_df.columns:
        courses_df[col] = courses_df[col].fillna("")
    else:
        courses_df[col] = ""

# === Precompute description embeddings ===
course_embeddings = semantic_model.encode(
    courses_df["Description"].tolist(),
    convert_to_tensor=True
)

# === Semantic recommender for career goals ===
def get_courses_for_job_semantic(job_title, top_k=10):
    query_embedding = semantic_model.encode(job_title, convert_to_tensor=True)
    cosine_scores = util.pytorch_cos_sim(query_embedding, course_embeddings)[0]
    top_results = torch.topk(cosine_scores, k=top_k)
    top_indices = top_results.indices.tolist()
    return courses_df.iloc[top_indices].reset_index(drop=True)[["Course Name", "Course Code"]]

# === Precompute individual embeddings for refinement ===
courses_df["embedding"] = courses_df["Description"].apply(
    lambda x: semantic_model.encode(str(x), convert_to_tensor=True)
)

# === Parse natural language prompt ===
def parse_prompt(prompt):
    prompt = prompt.lower()
    trimester_map = {
        "first": "T1", "1st": "T1", "s1": "T1",
        "second": "T2", "2nd": "T2", "s2": "T2",
        "third": "T3", "3rd": "T3", "s3": "T3",
        "fourth": "T4", "4th": "T4", "s4": "T4"
    }
    trimester = next((v for k, v in trimester_map.items() if k in prompt), None)

    if "out of program" in prompt or "out program" in prompt:
        course_type = "Out Program"
    elif "elective" in prompt:
        course_type = "Elective"
    else:
        course_type = None

    cleaned_prompt = re.sub(
        r"(i want|course|related to|about|in the|semester|trimester|elective|out of program|out program)",
        "", prompt, flags=re.IGNORECASE).strip()
    
    return cleaned_prompt, trimester, course_type

# === Semantic refinement from free-text ===
def search_courses_from_prompt(prompt, top_k=5):
    query, trimester, course_type = parse_prompt(prompt)
    filtered_df = courses_df.copy()

    if trimester:
        filtered_df = filtered_df[filtered_df["Trimester"].str.contains(trimester, na=False, case=False)]
    if course_type:
        filtered_df = filtered_df[filtered_df["Type"].str.contains(course_type, na=False, case=False)]

    if filtered_df.empty:
        return pd.DataFrame({"Message": ["No courses match the given filters."]})

    query_embedding = semantic_model.encode(query, convert_to_tensor=True)
    similarities = torch.tensor([
        torch.nn.functional.cosine_similarity(query_embedding, emb, dim=0).item()
        for emb in filtered_df["embedding"]
    ])
    top_indices = similarities.argsort(descending=True)[:top_k]

    return filtered_df.iloc[top_indices][["Course Name", "Trimester", "Type", "Professor", "Description"]]

# === Example usage ===
if __name__ == "__main__":
    user_prompt = input("Enter your course preference: ")
    results = search_courses_from_prompt(user_prompt, top_k=2)
    pd.set_option('display.max_colwidth', None)
    print(results)