import os
import pandas as pd
import numpy as np
import io
import sys
import traceback
import shutil
import json
import sklearn.model_selection
import sklearn.metrics
import joblib
import re
import time
from google import genai
from google.genai import types
from google.cloud import storage

class AutonomousMultiAgentSystem:
    def __init__(self, project_id=None, location="us-central1", gcs_bucket_name=None):
        self.client = genai.Client(
            vertexai=True, 
            project=project_id, 
            location=location
        )
        self.project_id = project_id
        self.model_id = "gemini-2.5-flash"
        self.gcs_bucket_name = gcs_bucket_name
        print(f"Multi-Agent System initialized with {self.model_id}")

    def _call_gemini(self, system_instruction, prompt):
        """共通のモデル呼び出し関数"""
        try:
            response = self.client.models.generate_content(
                model=self.model_id,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    temperature=0.1
                )
            )
            return response.text
        except Exception as e:
            print(f"API Error: {e}")
            return ""

    # 1. Strategy Agent (戦略担当)
    def agent_strategy(self, data_summary):
        system_prompt = """
        あなたは超一流の競技データサイエンスのグランドマスターです。
        データ構造から、このコンペティションで勝つための最適なモデリング戦略（バリデーション戦略、特徴量エンジニアリング、アルゴリズム選択）を立案してください。
        """
        return self._call_gemini(system_prompt, f"Dataset Summary:\n{data_summary}")

    # 2. EDA Agent (分析担当)
    def agent_eda(self, data_summary, data_head):
        system_prompt = """
        あなたはEDA（探索的データ分析）の専門家です。提供された統計情報とサンプルから、
        欠損値処理、エンコーディング、スケーリングなどの必要な前処理タスクを具体的にリストアップしてください。
        """
        prompt = f"Dataset Summary:\n{data_summary}\n\nSample Data:\n{data_head}"
        return self._call_gemini(system_prompt, prompt)

    # 3. Coder Agent (実装担当)
    def agent_coder(self, csv_path, target_column, strategy, eda_tasks, feedback=None):
        system_prompt = (
            "You are an Expert Python Coder for Machine Learning.\n"
            "Instructions:\n"
            f"1. Load '{csv_path}' and target '{target_column}'.\n"
            "2. Apply preprocessing and validation as requested.\n"
            "3. Save the trained model to 'model.joblib'.\n"
            "4. IMPORTANT: Print the final result in JSON format at the end of output like this:\n"
            "   print(f'===RESULT=== {{ \"score\": 0.85, \"metrics\": \"accuracy\" }}')\n"
            "Output ONLY the executable Python code inside a ```python block."
        )
        prompt = f"Strategy: {strategy}\nTasks: {eda_tasks}\nFeedback from previous run: {feedback if feedback else 'Initial version.'}"
        
        response_text = self._call_gemini(system_prompt, prompt)
        # より堅牢なマークダウン除去
        code_match = re.search(r"```python\s*(.*?)\s*```", response_text, re.DOTALL)
        code = code_match.group(1) if code_match else response_text.replace("```", "").strip()
        return code

    # 4. Reflection Agent (改善担当)
    def agent_reflection(self, code, logs, score):
        system_prompt = """
        あなたは実験結果を分析し、次の改善策を考えるMLエンジニアです。
        前回のコードと実行ログ（エラーやスコア）を分析し、精度向上のための具体的な指示を作成してください。
        """
        prompt = f"Code:\n{code}\n\nLogs:\n{logs}\n\nLast Score: {score}"
        return self._call_gemini(system_prompt, prompt)

    def execute_code(self, code):
        """コードを実行し、標準出力とスコアを取得する"""
        import lightgbm as lgb
        
        old_stdout = sys.stdout
        new_stdout = io.StringIO()
        sys.stdout = new_stdout
        
        # 実行環境に必要なモジュールを注入
        exec_globals = {
            "pd": pd, "np": np, "lgb": lgb, "joblib": joblib, "sklearn": sklearn,
            "model_selection": sklearn.model_selection, "metrics": sklearn.metrics,
            "__builtins__": __builtins__
        }
        
        success = True
        error_msg = ""
        try:
            exec(code, exec_globals)
        except Exception:
            success = False
            error_msg = traceback.format_exc()
        finally:
            sys.stdout = old_stdout
            
        output = new_stdout.getvalue()
        if error_msg:
            output += f"\nERROR:\n{error_msg}"
            
        # JSON形式のスコア抽出
        score = None
        result_match = re.search(r"===RESULT===\s*(\{.*?\})", output)
        if result_match:
            try:
                result_data = json.loads(result_match.group(1))
                score = result_data.get("score")
            except:
                pass
        
        return success, output, score

    def run_autonomous_pipeline(self, csv_path, target_column, project_name="default_analysis"):
        """メインの自律学習ループ"""
        # ディレクトリ構造の構築
        base_dir = os.path.join("projects", project_name)
        data_dir = os.path.join(base_dir, "data")
        plan_dir = os.path.join(base_dir, "plan")
        exp_root_dir = os.path.join(base_dir, "experiments")

        for d in [data_dir, plan_dir, exp_root_dir]:
            os.makedirs(d, exist_ok=True)

        # データの移動と統計情報の取得
        project_csv_path = os.path.join(data_dir, "test.csv")
        shutil.copy(csv_path, project_csv_path)

        df = pd.read_csv(csv_path)
        buffer = io.StringIO()
        df.info(buf=buffer)
        summary_str = buffer.getvalue()
        head_str = df.head().to_string()
        
        print("[Step 1] Planning Strategy...")
        strategy = self.agent_strategy(summary_str)
        # 実験計画の保存
        with open(os.path.join(plan_dir, "experiment_plan.md"), "w", encoding="utf-8") as f:
            f.write(strategy)
        
        print("[Step 2] Analyzing Preprocessing Tasks...")
        eda_tasks = self.agent_eda(summary_str, head_str)
        
        feedback = None
        for i in range(3):
            run_dir = os.path.join(exp_root_dir, f"run_{i+1}")
            os.makedirs(run_dir, exist_ok=True)

            print(f"\n--- Iteration {i+1} (Folder: {run_dir}) ---")
            print("[Step 3] Generating Code...")
            code = self.agent_coder(project_csv_path, target_column, strategy, eda_tasks, feedback)
            
            # コードの保存
            with open(os.path.join(run_dir, "experiment_code.py"), "w", encoding="utf-8") as f:
                f.write(code)
            
            print("[Step 4] Executing Pipeline...")
            success, logs, score = self.execute_code(code)

            # 分析結果の保存
            analysis_results = {
                "iteration": i + 1,
                "score": score,
                "success": success,
                "logs": logs
            }
            with open(os.path.join(run_dir, "analysis_results.json"), "w", encoding="utf-8") as f:
                json.dump(analysis_results, f, indent=4, ensure_ascii=False)
            
            if success and score is not None:
                print(f"Success! Final Score: {score}")
                # 成功したモデルを実験フォルダにもコピー
                if os.path.exists('model.joblib'):
                    shutil.copy('model.joblib', os.path.join(run_dir, 'model.joblib'))

                # 学習済みモデルのGCS永続化
                if self.gcs_bucket_name:
                    storage_client = storage.Client(project=self.project_id)
                    bucket = storage_client.bucket(self.gcs_bucket_name)
                    blob = bucket.blob('model.joblib')
                    blob.upload_from_filename('model.joblib')
                    print(f"Model successfully saved to gs://{self.gcs_bucket_name}/model.joblib")
                return True, f"Pipeline Succeeded with Score: {score}"
            
            print(f"Attempt failed or score missing. Analyzing for improvement...")
            print(f"Log Tail: {logs[-200:].strip()}")
            feedback = self.agent_reflection(code, logs, score)
            
        return False, "Failed to achieve a valid result within max retries."