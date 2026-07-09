import os
import json
import pickle
import httpx
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, Depends, HTTPException, status, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session

from backend.database import init_db, get_db, User, UserSolvedQuestion

# Initialize database
init_db()

# Create local upload directory if not exists
UPLOAD_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)

# Register stub class in local scope to allow unpickling from scripts.train_recommender
sys_module = __import__('sys')
# Make sure pickle can resolve scripts.train_recommender
sys_module.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    from backend.scripts.train_recommender import QuestionRecommender
except ImportError:
    class QuestionRecommender:
        pass

app = FastAPI(
    title="LeetPath Unified Backend",
    description="Unified Python FastAPI backend serving recommendations and user profile sync",
    version="2.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model cache
recommender_model = None

def get_recommender():
    global recommender_model
    if recommender_model is None:
        pkl_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model", "recommender.pkl")
        if os.path.exists(pkl_path):
            try:
                with open(pkl_path, "rb") as f:
                    data = pickle.load(f)
                recommender_model = data
                print("Successfully loaded pickled recommender model.")
            except Exception as e:
                print(f"Error loading recommender pickle: {e}")
        else:
            print(f"Recommender pickle not found yet at '{pkl_path}'.")
    return recommender_model

# --- Pydantic Schemas ---
class EmailRequest(BaseModel):
    email: str

class UserSchema(BaseModel):
    email: str
    username: Optional[str] = ""
    name: Optional[str] = "N/A"
    institution: Optional[str] = "N/A"

class SolvedQuestionRequest(BaseModel):
    email: str
    question_slug: str

class RecommendRequest(BaseModel):
    solved_questions: List[str]
    count: Optional[int] = 10

class FilenameRequest(BaseModel):
    filename: str

# --- Endpoints Replicating Go Scraper Backend ---

@app.post("/addUser", status_code=status.HTTP_201_CREATED)
def add_user(user_req: UserSchema, db: Session = Depends(get_db)):
    # Check if user already exists
    existing = db.query(User).filter(User.email == user_req.email).first()
    if existing:
        return {"status": True, "inserted_id": existing.id}

    username = user_req.username
    if not username:
        username = user_req.email.split("@")[0]

    db_user = User(
        email=user_req.email,
        username=username,
        name=user_req.name or "N/A",
        institution=user_req.institution or "N/A",
        easy_solved=0,
        medium_solved=0,
        hard_solved=0
    )
    db.add(db_user)
    db.commit()
    db.refresh(db_user)
    return {"status": True, "inserted_id": db_user.id}

@app.patch("/updateUser")
@app.post("/updateUser")
def update_user(update_data: Dict[str, Any], db: Session = Depends(get_db)):
    email = update_data.get("email")
    if not email:
        raise HTTPException(status_code=400, detail="Email is required")

    user = db.query(User).filter(User.email == email).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    # Update username, name, institution if provided
    if "username" in update_data:
        new_username = update_data["username"]
        # Check uniqueness
        dup = db.query(User).filter(User.username == new_username).first()
        if dup and dup.email != email:
            raise HTTPException(status_code=409, detail="Username already exists")
        user.username = new_username

    if "name" in update_data:
        user.name = update_data["name"]
    if "institution" in update_data:
        user.institution = update_data["institution"]

    db.commit()
    return {"status": True, "message": "User data updated"}

@app.post("/getUserData")
def get_user_data(req: EmailRequest, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == req.email).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    solved_list = db.query(UserSolvedQuestion).filter(UserSolvedQuestion.user_email == req.email).all()
    solved_questions = [q.question_slug for q in solved_list]

    return {
        "status": True,
        "_id": str(user.id),
        "email": user.email,
        "username": user.username,
        "name": user.name,
        "institution": user.institution,
        "solved": {
            "easy": user.easy_solved,
            "medium": user.medium_solved,
            "hard": user.hard_solved
        },
        "solved_questions": solved_questions
    }

@app.post("/getSolvedQuestions")
def get_solved_questions(req: EmailRequest, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == req.email).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    solved_list = db.query(UserSolvedQuestion).filter(UserSolvedQuestion.user_email == req.email).all()
    solved_questions = [q.question_slug for q in solved_list]

    if not solved_questions:
        solved_questions = ["two-sum"] # Default list matching main.go line 92

    return {"status": True, "solved_questions": solved_questions}

@app.post("/addSolvedQuestion")
def add_solved_question(req: SolvedQuestionRequest, db: Session = Depends(get_db)):
    # Verify user exists
    user = db.query(User).filter(User.email == req.email).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    # Check if already solved
    existing = db.query(UserSolvedQuestion).filter(
        UserSolvedQuestion.user_email == req.email,
        UserSolvedQuestion.question_slug == req.question_slug
    ).first()
    if existing:
        raise HTTPException(status_code=409, detail="Question already solved")

    db_solved = UserSolvedQuestion(user_email=req.email, question_slug=req.question_slug)
    db.add(db_solved)
    db.commit()
    return {"status": True, "message": "Question added to solved list"}

@app.post("/removeSolvedQuestion")
def remove_solved_question(req: SolvedQuestionRequest, db: Session = Depends(get_db)):
    existing = db.query(UserSolvedQuestion).filter(
        UserSolvedQuestion.user_email == req.email,
        UserSolvedQuestion.question_slug == req.question_slug
    ).first()
    if not existing:
        raise HTTPException(status_code=404, detail="Question not found in solved list")

    db.delete(existing)
    db.commit()
    return {"status": True, "message": "Question removed from solved list"}

@app.post("/getStats")
def get_stats(req: EmailRequest, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == req.email).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    solved_list = db.query(UserSolvedQuestion).filter(UserSolvedQuestion.user_email == req.email).all()
    solved_questions = [q.question_slug for q in solved_list]

    return {
        "status": True,
        "userStats": {
            "easy": user.easy_solved,
            "medium": user.medium_solved,
            "hard": user.hard_solved
        },
        "solved_questions": solved_questions
    }

@app.post("/updateSolvedWithLeetCode")
async def update_solved_with_leetcode(req: EmailRequest, db: Session = Depends(get_db)):
    user = db.query(User).filter(User.email == req.email).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    if not user.username:
        return {"status": True, "message": "LeetCode username not provided, skipping update"}

    # Fetch stats from LeetCode GraphQL
    query = """
    query getUserProfile($username: String!) {
        matchedUser(username: $username) {
            submitStats {
                acSubmissionNum {
                    difficulty
                    count
                }
            }
        }
    }
    """
    
    payload = {
        "query": query,
        "variables": {"username": user.username}
    }
    
    headers = {
        "Content-Type": "application/json",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"
    }
    
    async with httpx.AsyncClient() as client:
        try:
            resp = await client.post("https://leetcode.com/graphql", json=payload, headers=headers, timeout=10.0)
            if resp.status_code != 200:
                raise HTTPException(status_code=502, detail="Failed to fetch stats from LeetCode API.")
            
            res_data = resp.json()
            user_data = res_data.get("data", {}).get("matchedUser")
            if not user_data:
                raise HTTPException(status_code=404, detail=f"LeetCode user '{user.username}' not found.")
                
            stats_list = user_data.get("submitStats", {}).get("acSubmissionNum", []) or []
            
            easy_cnt = 0
            medium_cnt = 0
            hard_cnt = 0
            
            for item in stats_list:
                diff = item.get("difficulty")
                count = item.get("count", 0)
                if diff == "Easy":
                    easy_cnt = count
                elif diff == "Medium":
                    medium_cnt = count
                elif diff == "Hard":
                    hard_cnt = count
                    
            # Update user stats
            user.easy_solved = easy_cnt
            user.medium_solved = medium_cnt
            user.hard_solved = hard_cnt
            db.commit()
            
            return {
                "status": True,
                "message": "Solved stats updated",
                "solved": {
                    "easy": easy_cnt,
                    "medium": medium_cnt,
                    "hard": hard_cnt
                }
            }
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Error scraping LeetCode stats: {str(e)}")

# --- Endpoints Replicating Flask Model Backend ---

@app.post("/recommend")
def recommend(req: RecommendRequest):
    model = get_recommender()
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="ML Recommendation model is not loaded. Please wait or run scripts/train_recommender.py."
        )

    # Call exact model graph neighbor-ranking logic
    recommendations = model.recommend_questions(req.solved_questions, req.count)
    return {"recommendations": recommendations}

@app.post("/upload")
def upload_file(file: UploadFile = File(...), filename: str = Form(...)):
    """Saves profile image uploads locally on disk instead of GCP bucket."""
    try:
        dest_path = os.path.join(UPLOAD_DIR, filename)
        with open(dest_path, "wb") as f:
            f.write(file.file.read())
        return {"message": f"File uploaded successfully as {filename}."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to upload file: {str(e)}")

@app.post("/download")
def download_file(req: FilenameRequest):
    """Serves profile images locally from disk."""
    dest_path = os.path.join(UPLOAD_DIR, req.filename)
    if not os.path.exists(dest_path):
        raise HTTPException(status_code=404, detail=f"File {req.filename} not found.")
    return FileResponse(dest_path)

@app.delete("/delete")
@app.post("/delete")
def delete_file(req: FilenameRequest):
    """Deletes profile image from disk."""
    dest_path = os.path.join(UPLOAD_DIR, req.filename)
    if os.path.exists(dest_path):
        os.remove(dest_path)
        return {"message": f"File {req.filename} deleted successfully."}
    return {"message": f"File {req.filename} not found, nothing to delete."}
