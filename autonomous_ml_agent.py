import pandas as pd
import numpy as np
import io
import traceback
import joblib
import lightgbm as lgb
import sklearn
import sklearn.model_selection
import sklearn.metrics
from google import genai
from google.genai import types
import re
import time
from google.cloud import storage

class AutonomousMLAgent:
    def __init__(self, project_id=None, location="us-central1", gcs_bucket_name=None):
        # vertexai=True を設定することで、Google Cloud のクレジットが使用される Vertex AI を利用します。
        # 認証は 'gcloud auth application-default login' で行われたものを使用します。
        self.client = genai.Client(
            vertexai=True, 
            project=project_id, 
            location=location
        )
        self.project_id = project_id
        self.model_id = "gemini-2.5-flash"
        self.gcs_bucket_name = gcs_bucket_name
        print(f"Initialized AutonomousMLAgent with model: {self.model_id} in {location}")

    def analyze_and_run(self, csv_path, target_column, max_retries=3):
        # データの統計情報を取得してGeminiに送る準備
        df = pd.read_csv(csv_path)
        buffer = io.StringIO()
        df.info(buf=buffer)
        data_info = buffer.getvalue()
        data_head = df.head().to_string()

        prompt = f"""
You are an expert Data Scientist. Build a Machine Learning pipeline.
Dataset Info:
{data_info}

Sample Data:
{data_head}

Task:
1. Load the CSV from '{csv_path}'.
2. The target column is '{target_column}'.
3. Preprocess data (handling missing values, encoding).
4. Train a LightGBM model.
5. Save the model as 'model.joblib'.

Output ONLY the executable Python code. Do not use markdown code blocks like ```python.
"""
        current_prompt = prompt
        for attempt in range(max_retries):
            print(f"--- Attempt {attempt + 1} ---")
            
            try:
                response = self.client.models.generate_content(
                    model=self.model_id,
                    contents=current_prompt,
                    config=types.GenerateContentConfig(temperature=0.1)
                )
            except Exception as e:
                if "429" in str(e):
                    print("Rate limit hit. Waiting 10 seconds...")
                    time.sleep(10)
                    # リトライ回数を消費せずに継続
                    continue
                return False, f"Gemini API Error: {str(e)}"
            
            # More robust code extraction using regex
            # Note: handle both ```python and ``` without language spec
            code_match = re.search(r"```(?:python)?\s*(.*?)\s*```", response.text, re.DOTALL)
            code = code_match.group(1) if code_match else response.text.replace("```", "").strip()
            
            print("--- Generated Code ---")
            print(code)
            print("----------------------")

            try:
                # 実行コンテキストを用意して実行
                # 生成されたコードがよく使うライブラリをあらかじめ注入しておくことで成功率を上げます
                exec_globals = {
                    "pd": pd, 
                    "np": np,
                    "joblib": joblib,
                    "lgb": lgb,
                    "lightgbm": lgb,
                    "sklearn": sklearn,
                    "model_selection": sklearn.model_selection,
                    "metrics": sklearn.metrics,
                    "csv_path": csv_path, 
                    "target_column": target_column,
                    "__builtins__": __builtins__
                }
                exec(code, exec_globals)
                
                # モデルをGCSにアップロード
                if self.gcs_bucket_name:
                    storage_client = storage.Client(project=self.project_id)
                    bucket = storage_client.bucket(self.gcs_bucket_name)
                    blob = bucket.blob('model.joblib')
                    blob.upload_from_filename('model.joblib')
                    print(f"Model uploaded to gs://{self.gcs_bucket_name}/model.joblib")
                return True, "Success"
            except Exception:
                error_msg = traceback.format_exc()
                print(f"Error: {error_msg}")
                # 自己修復のためのフィードバック
                current_prompt = f"The previous code failed with this error:\n{error_msg}\n\nFix the code and provide the full corrected version:\n{code}"
        
        return False, "Failed after max retries"
