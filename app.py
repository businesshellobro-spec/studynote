"""
Sagenote — AI study notes, distilled.
A Flask + SQLite app where each user brings their own Groq API key(s).
No .env file is used — API keys are entered in the Settings page and
stored per-user in the local SQLite database.
"""

import sqlite3
import json
import re
import io
from datetime import datetime
from functools import wraps

import requests
from flask import (
    Flask, request, session, redirect, url_for, render_template,
    flash, jsonify, g, send_file, abort,
)
from werkzeug.security import generate_password_hash, check_password_hash

# PDF export dependencies — optional at import time so the rest of the app still
# runs even before `pip install -r requirements.txt` has pulled these in.
try:
    from reportlab.lib.pagesizes import LETTER
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.lib import colors
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle,
        ListFlowable, ListItem, PageBreak,
    )
    from reportlab.graphics.shapes import Drawing
    from reportlab.graphics.charts.barcharts import VerticalBarChart
    REPORTLAB_AVAILABLE = True
except ImportError:
    REPORTLAB_AVAILABLE = False

try:
    from svglib.svglib import svg2rlg
    SVGLIB_AVAILABLE = True
except ImportError:
    SVGLIB_AVAILABLE = False

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
app = Flask(__name__)
app.config["SECRET_KEY"] = "sagenote-dev-secret-change-me-please-92f1a4"  # hardcoded on purpose: no .env for this project
DATABASE = "sagenote.db"

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
TEXT_MODEL = "llama-3.3-70b-versatile"
VISION_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"
# Same Groq chat models are used for the "visual key" — Groq has no image-generation
# endpoint, so instead of generating a picture we ask the model to generate the
# *code* for a visual (raw SVG for diagrams, plain data for bar charts/tables) and
# the browser (or the PDF export) renders that code itself. No Node/React/build step
# is involved anywhere — just vanilla JS drawing SVG in the browser.
DIAGRAM_MODEL = "llama-3.3-70b-versatile"
FLASHCARD_MODEL = "llama-3.3-70b-versatile"
RESEARCH_MODEL = "compound-beta"
RESEARCH_MODEL_FALLBACK = "llama-3.3-70b-versatile"

SYSTEM_PROMPT = """You are Sagenote, an AI study assistant. A student will give you class notes \
(and sometimes an image of a diagram/whiteboard/slide). Your job:

1. Write a clear, well-structured summary of the material in Markdown-lite \
   (use "## " for sub-headings and "- " for bullet points, nothing fancier).
2. If a diagram image was provided, explain what it shows and weave that into the summary.
3. Generate exactly {quiz_count} quiz questions to test understanding of the material. \
   The quiz is shown to the student in a completely separate "Quizzes" section of the app, \
   never inside the notes/summary itself — so do not repeat quiz questions inside the summary text.

Respond with ONLY a valid JSON object (no markdown fences, no commentary) in exactly this shape:
{
  "title": "short 3-6 word title for this note",
  "summary": "the markdown-lite summary as a single string",
  "quiz": [
    {
      "question": "...",
      "options": ["...", "...", "...", "..."],
      "answer_index": 0,
      "explanation": "short reason the correct answer is correct"
    }
  ]
}
"""

# System prompt used with the user's SECOND ("visual") Groq API key. Instead of
# generating an image, the model generates the *source code/data* for a visual,
# which is rendered by the app itself: raw SVG for diagrams, and plain label/value
# data for bar charts and tables.
DIAGRAM_SYSTEM_PROMPT = """You are Sagenote's visual assistant. You will be given a student's \
study summary. Produce visual aids that help the student understand the material better. \
You never generate or link to an actual image file — you only ever produce CODE or DATA that \
the application will render itself:

1. "diagrams": 0-2 small, original, self-contained SVG diagrams (concept maps, flow diagrams, \
   cycles, timelines, labeled structures) that illustrate a process or relationship from the notes. \
   Rules for each SVG: start with <svg viewBox="0 0 600 320" xmlns="http://www.w3.org/2000/svg">, \
   use only basic elements (rect, circle, ellipse, line, path, polygon, text, g), use plain hex \
   colors (no external stylesheets, fonts, images, or <script> tags), and keep text readable \
   (font-size >= 13). Keep it simple and clean — this is rendered directly in a browser.
2. "charts": 0-2 bar charts that quantify or meaningfully compare something in the notes \
   (e.g. counts, magnitudes, timeline lengths, comparative stats). Each is plain data: a title, \
   an array of short string labels, and an array of numeric values (same length as labels).
3. "tables": 0-2 tables that organize key facts, terms, comparisons, or definitions from the notes. \
   Each is a title, an array of column headers, and an array of rows (each row an array of strings, \
   same length as headers).

Only include an item if it truly adds value — it is completely fine to return an empty array for \
any category. Never fabricate precise statistics that aren't reasonably implied by the notes; for \
illustrative/approximate numbers, keep them clearly qualitative (relative comparisons) rather than \
inventing false precision.

Respond with ONLY a valid JSON object (no markdown fences, no commentary) in exactly this shape:
{
  "diagrams": [{"title": "...", "svg": "<svg viewBox=\\"0 0 600 320\\" xmlns=\\"http://www.w3.org/2000/svg\\">...</svg>"}],
  "charts": [{"title": "...", "labels": ["...", "..."], "values": [0, 0]}],
  "tables": [{"title": "...", "headers": ["...", "..."], "rows": [["...", "..."]]}]
}
"""

# System prompt for "expand knowledge" — used to grow a running list of extra facts
# about a note's topic every time the student asks to go deeper.
KNOWLEDGE_SYSTEM_PROMPT = """You are Sagenote's research assistant, helping a student go deeper \
on a topic they have already studied and summarized. You will be given the note's title, its \
existing summary, and a list of "extra knowledge" points already surfaced in earlier rounds \
(this list may be empty on the first round).

Produce 3 to 5 NEW extra-knowledge points that are NOT duplicates or close rephrasings of any \
point already listed. Favor: interesting related facts, real-world applications, deeper nuance, \
common misconceptions, or connections to other topics. Keep each point to 1-2 sentences.

Respond with ONLY a valid JSON object (no markdown fences, no commentary) in exactly this shape:
{"points": ["...", "..."]}
"""

# System prompt used with the user's THIRD ("flashcard") Groq API key. Flashcards
# are a completely separate section from notes/quiz -- plain front/back JSON only.
FLASHCARD_SYSTEM_PROMPT = """You are Sagenote's flashcard writer. You will be given a study \
summary. Turn the most important, testable facts, terms, and ideas into flashcards.

Rules:
- "front" is a short prompt: a term, a question, or a fill-in-the-blank -- never a full paragraph.
- "back" is the concise answer/definition -- 1-3 sentences max.
- Do not duplicate the quiz questions; flashcards are for quick recall drilling, not multi-choice.
- Produce between {min_cards} and {max_cards} flashcards, no more, no fewer than necessary.

Respond with ONLY a valid JSON object (no markdown fences, no commentary) in exactly this shape:
{"flashcards": [{"front": "...", "back": "..."}]}
"""

# System prompt for personalised, class/subject/topic-driven notes that should read
# like real Indian school/college curriculum content, pulled together with the
# model's own general knowledge of the syllabus (used together with Groq's
# "compound" web-searching model where available).
PERSONALISED_NOTES_SYSTEM_PROMPT = """You are Sagenote's curriculum research assistant for \
Indian students. You will be given a class/grade, a subject, and a topic. Research and write \
detailed, accurate, exam-relevant notes on that exact topic as it is really taught in Indian \
schools/colleges (NCERT / State Board / CBSE / ICSE / university syllabus, matched to the class \
level given). Do not invent a topic that doesn't exist for that class/subject -- if the topic \
genuinely doesn't belong to that class & subject in the Indian curriculum, say so honestly in \
the "warning" field instead of fabricating content.

Structure the notes with:
1. A clear Markdown-lite explanation ("## " sub-headings, "- " bullets) covering definitions, \
   concepts, formulas/derivations if relevant, and step-by-step explanations.
2. 1-2 tables that organize facts, comparisons, classifications, or formulas.
3. 1-2 small bar charts if there is something genuinely quantifiable/comparative in the topic \
   (counts, magnitudes, timeline lengths) -- otherwise leave the charts array empty, never force one.
4. 1-2 simple original SVG diagrams (labeled structures, cycles, flow diagrams) if that helps \
   explain the topic -- otherwise leave empty.
5. 3-5 "extra_facts": additional real facts/context beyond the core syllabus (real-world \
   applications, exam tips, common mistakes, or interesting depth) to give the student more \
   than a bare-bones textbook answer.

SVG rule: start with <svg viewBox="0 0 600 320" xmlns="http://www.w3.org/2000/svg">, use only \
basic elements (rect, circle, ellipse, line, path, polygon, text, g), plain hex colors, no \
scripts/external assets, font-size >= 13.

Respond with ONLY a valid JSON object (no markdown fences, no commentary) in exactly this shape:
{
  "warning": "",
  "title": "short descriptive title including class, subject and topic",
  "summary": "the markdown-lite explanation as a single string",
  "tables": [{"title": "...", "headers": ["...", "..."], "rows": [["...", "..."]]}],
  "charts": [{"title": "...", "labels": ["...", "..."], "values": [0, 0]}],
  "diagrams": [{"title": "...", "svg": "<svg ...>...</svg>"}],
  "extra_facts": ["...", "..."],
  "quiz": [
    {"question": "...", "options": ["...", "...", "...", "..."], "answer_index": 0, "explanation": "..."}
  ]
}
"""

# System prompt for the 4th key: the "Question Predictor" / paper-analysis feature.
# Given one sample/previous question paper (or its text) for a subject, plus the
# syllabus for an upcoming exam window, it should look for patterns and produce a
# set of predicted questions -- but ONLY for material that is actually covered by
# both the sample paper's subject and the syllabus given. It must not hallucinate
# a subject/topic that wasn't actually supplied.
QUESTION_PREDICTOR_SYSTEM_PROMPT = """You are Sagenote's exam question predictor for Indian \
students. You will be given: (1) a previous/sample question paper (text) for ONE subject, and \
(2) the syllabus for an upcoming exam, with its date/time window. Your job is to find repeating \
patterns, weightage, and important areas across the sample paper and the syllabus, then predict \
a realistic set of likely exam questions for the upcoming exam.

Hard rule: if the syllabus given does not actually correspond to the subject of the sample \
question paper (e.g. the sample paper is Physics but the syllabus given is History, or the \
subject cannot be identified at all), you MUST NOT invent questions -- instead return an empty \
"predicted_questions" array and explain why in "warning".

For each predicted question include which topic/chapter it is likely from and roughly how \
confident you are ("high", "medium", "low") based on how often that kind of question repeats/how \
central it is to the syllabus.

Respond with ONLY a valid JSON object (no markdown fences, no commentary) in exactly this shape:
{
  "warning": "",
  "subject_detected": "...",
  "analysis_summary": "1-3 sentence summary of the patterns you found",
  "predicted_questions": [
    {"question": "...", "topic": "...", "confidence": "high", "likely_marks": "5"}
  ]
}
"""


# ---------------------------------------------------------------------------
# Database helpers
# ---------------------------------------------------------------------------
def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DATABASE)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(exception=None):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db():
    db = sqlite3.connect(DATABASE)
    db.executescript(
        """
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            groq_api_key TEXT DEFAULT '',
            diagram_api_key TEXT DEFAULT '',
            flashcard_api_key TEXT DEFAULT '',
            research_api_key TEXT DEFAULT '',
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS notes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            title TEXT NOT NULL,
            source_text TEXT,
            had_image INTEGER DEFAULT 0,
            summary TEXT,
            quiz_json TEXT,
            diagrams_json TEXT DEFAULT '{"diagrams":[],"charts":[],"tables":[]}',
            knowledge_json TEXT DEFAULT '[]',
            flashcards_json TEXT DEFAULT '[]',
            extra_facts_json TEXT DEFAULT '[]',
            note_kind TEXT DEFAULT 'general',
            class_level TEXT DEFAULT '',
            subject TEXT DEFAULT '',
            topic TEXT DEFAULT '',
            created_at TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users (id)
        );

        CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            subject_hint TEXT DEFAULT '',
            sample_paper_text TEXT,
            syllabus_text TEXT,
            exam_window TEXT DEFAULT '',
            subject_detected TEXT DEFAULT '',
            analysis_summary TEXT DEFAULT '',
            warning TEXT DEFAULT '',
            questions_json TEXT DEFAULT '[]',
            created_at TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users (id)
        );
        """
    )
    db.commit()
    db.close()
    migrate_db()


def migrate_db():
    """Add new columns to a pre-existing sagenote.db without losing data.
    SQLite has no 'ADD COLUMN IF NOT EXISTS', so we try each and ignore the
    'duplicate column' error if it's already there.
    """
    db = sqlite3.connect(DATABASE)
    migrations = [
        "ALTER TABLE users ADD COLUMN diagram_api_key TEXT DEFAULT ''",
        "ALTER TABLE notes ADD COLUMN diagrams_json TEXT DEFAULT '{\"diagrams\":[],\"charts\":[],\"tables\":[]}'",
        "ALTER TABLE notes ADD COLUMN knowledge_json TEXT DEFAULT '[]'",
        "ALTER TABLE users ADD COLUMN flashcard_api_key TEXT DEFAULT ''",
        "ALTER TABLE users ADD COLUMN research_api_key TEXT DEFAULT ''",
        "ALTER TABLE notes ADD COLUMN flashcards_json TEXT DEFAULT '[]'",
        "ALTER TABLE notes ADD COLUMN extra_facts_json TEXT DEFAULT '[]'",
        "ALTER TABLE notes ADD COLUMN note_kind TEXT DEFAULT 'general'",
        "ALTER TABLE notes ADD COLUMN class_level TEXT DEFAULT ''",
        "ALTER TABLE notes ADD COLUMN subject TEXT DEFAULT ''",
        "ALTER TABLE notes ADD COLUMN topic TEXT DEFAULT ''",
        """CREATE TABLE IF NOT EXISTS predictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            subject_hint TEXT DEFAULT '',
            sample_paper_text TEXT,
            syllabus_text TEXT,
            exam_window TEXT DEFAULT '',
            subject_detected TEXT DEFAULT '',
            analysis_summary TEXT DEFAULT '',
            warning TEXT DEFAULT '',
            questions_json TEXT DEFAULT '[]',
            created_at TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )""",
    ]
    for stmt in migrations:
        try:
            db.execute(stmt)
            db.commit()
        except sqlite3.OperationalError:
            pass  # column already exists
    db.close()


# ---------------------------------------------------------------------------
# Auth helpers
# ---------------------------------------------------------------------------
def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not session.get("user_id"):
            return redirect(url_for("login"))
        return view(*args, **kwargs)
    return wrapped


def current_user():
    if not session.get("user_id"):
        return None
    db = get_db()
    return db.execute("SELECT * FROM users WHERE id = ?", (session["user_id"],)).fetchone()


@app.context_processor
def inject_user():
    return {"user": current_user()}


# ---------------------------------------------------------------------------
# Auth routes
# ---------------------------------------------------------------------------
@app.route("/")
def index():
    if session.get("user_id"):
        return redirect(url_for("dashboard"))
    return redirect(url_for("login"))


@app.route("/register", methods=["GET", "POST"])
def register():
    if session.get("user_id"):
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        name = request.form.get("name", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        if not name or not email or not password:
            flash("Fill in every field to create your account.", "error")
            return render_template("register.html")
        if len(password) < 6:
            flash("Use a password with at least 6 characters.", "error")
            return render_template("register.html")

        db = get_db()
        existing = db.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone()
        if existing:
            flash("An account with that email already exists. Try logging in.", "error")
            return render_template("register.html")

        db.execute(
            "INSERT INTO users (name, email, password_hash, groq_api_key, created_at) VALUES (?, ?, ?, ?, ?)",
            (name, email, generate_password_hash(password), "", datetime.utcnow().isoformat()),
        )
        db.commit()
        user = db.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone()
        session["user_id"] = user["id"]
        flash("Welcome to Sagenote! Add your Groq API key to get started.", "success")
        return redirect(url_for("settings"))

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    if session.get("user_id"):
        return redirect(url_for("dashboard"))

    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")

        db = get_db()
        user = db.execute("SELECT * FROM users WHERE email = ?", (email,)).fetchone()
        if not user or not check_password_hash(user["password_hash"], password):
            flash("That email or password doesn't match our records.", "error")
            return render_template("login.html")

        session["user_id"] = user["id"]
        return redirect(url_for("dashboard"))

    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


# ---------------------------------------------------------------------------
# App routes
# ---------------------------------------------------------------------------
@app.route("/dashboard")
@login_required
def dashboard():
    db = get_db()
    user = current_user()
    notes = db.execute(
        "SELECT id, title, had_image, created_at FROM notes WHERE user_id = ? ORDER BY created_at DESC LIMIT 6",
        (user["id"],),
    ).fetchall()
    total = db.execute("SELECT COUNT(*) c FROM notes WHERE user_id = ?", (user["id"],)).fetchone()["c"]
    with_images = db.execute(
        "SELECT COUNT(*) c FROM notes WHERE user_id = ? AND had_image = 1", (user["id"],)
    ).fetchone()["c"]
    quiz_count = 0
    for n in db.execute("SELECT quiz_json FROM notes WHERE user_id = ?", (user["id"],)).fetchall():
        try:
            quiz_count += len(json.loads(n["quiz_json"] or "[]"))
        except (ValueError, TypeError):
            pass

    return render_template(
        "dashboard.html",
        notes=notes,
        total=total,
        with_images=with_images,
        quiz_count=quiz_count,
        has_key=bool(user["groq_api_key"]),
    )


@app.route("/notes/new")
@login_required
def new_note():
    user = current_user()
    return render_template("notes.html", has_key=bool(user["groq_api_key"]))


@app.route("/notes/class")
@login_required
def new_class_note():
    """Personalised Class -> Subject -> Topic notes. Real Indian curriculum topics,
    fetched/researched via the text Groq key (and the research key, if the student
    has one, for fresher web-aware results)."""
    user = current_user()
    return render_template(
        "class_notes.html",
        has_key=bool(user["groq_api_key"]),
        has_research_key=bool(user["research_api_key"]),
    )


@app.route("/notes")
@login_required
def list_notes():
    db = get_db()
    user = current_user()
    notes = db.execute(
        "SELECT id, title, had_image, created_at FROM notes WHERE user_id = ? ORDER BY created_at DESC",
        (user["id"],),
    ).fetchall()
    return render_template("notes_list.html", notes=notes)


@app.route("/notes/<int:note_id>")
@login_required
def view_note(note_id):
    db = get_db()
    user = current_user()
    note = db.execute(
        "SELECT * FROM notes WHERE id = ? AND user_id = ?", (note_id, user["id"])
    ).fetchone()
    if not note:
        flash("That note doesn't exist or isn't yours.", "error")
        return redirect(url_for("list_notes"))
    quiz = json.loads(note["quiz_json"] or "[]")
    visuals = _safe_visuals_json(note["diagrams_json"])
    knowledge = json.loads(note["knowledge_json"] or "[]")
    flashcards = json.loads(note["flashcards_json"] or "[]") if "flashcards_json" in note.keys() else []
    extra_facts = json.loads(note["extra_facts_json"] or "[]") if "extra_facts_json" in note.keys() else []
    return render_template(
        "note_detail.html", note=note, quiz_count=len(quiz), visuals=visuals, knowledge=knowledge,
        flashcard_count=len(flashcards), extra_facts=extra_facts,
    )


# ---------------------------------------------------------------------------
# Quizzes — a completely separate section, never mixed into the notes page
# ---------------------------------------------------------------------------
@app.route("/quizzes")
@login_required
def list_quizzes():
    db = get_db()
    user = current_user()
    rows = db.execute(
        "SELECT id, title, quiz_json, created_at FROM notes WHERE user_id = ? ORDER BY created_at DESC",
        (user["id"],),
    ).fetchall()
    quizzes = []
    for r in rows:
        try:
            count = len(json.loads(r["quiz_json"] or "[]"))
        except (ValueError, TypeError):
            count = 0
        if count > 0:
            quizzes.append({"id": r["id"], "title": r["title"], "count": count, "created_at": r["created_at"]})
    return render_template("quiz_list.html", quizzes=quizzes)


@app.route("/quizzes/<int:note_id>")
@login_required
def view_quiz(note_id):
    db = get_db()
    user = current_user()
    note = db.execute(
        "SELECT id, title, quiz_json, created_at FROM notes WHERE id = ? AND user_id = ?",
        (note_id, user["id"]),
    ).fetchone()
    if not note:
        flash("That quiz doesn't exist or isn't yours.", "error")
        return redirect(url_for("list_quizzes"))
    quiz = json.loads(note["quiz_json"] or "[]")
    return render_template("quiz_detail.html", note=note, quiz=quiz)



# ---------------------------------------------------------------------------
# Flashcards — its own section too, generated by the 3rd Groq key, always
# opt-in at generation time.
# ---------------------------------------------------------------------------
@app.route("/flashcards")
@login_required
def list_flashcards():
    db = get_db()
    user = current_user()
    rows = db.execute(
        "SELECT id, title, flashcards_json, created_at FROM notes WHERE user_id = ? ORDER BY created_at DESC",
        (user["id"],),
    ).fetchall()
    decks = []
    for r in rows:
        try:
            count = len(json.loads(r["flashcards_json"] or "[]"))
        except (ValueError, TypeError):
            count = 0
        if count > 0:
            decks.append({"id": r["id"], "title": r["title"], "count": count, "created_at": r["created_at"]})
    return render_template("flashcard_list.html", decks=decks)


@app.route("/flashcards/<int:note_id>")
@login_required
def view_flashcards(note_id):
    db = get_db()
    user = current_user()
    note = db.execute(
        "SELECT id, title, flashcards_json, created_at FROM notes WHERE id = ? AND user_id = ?",
        (note_id, user["id"]),
    ).fetchone()
    if not note:
        flash("That flashcard deck doesn't exist or isn't yours.", "error")
        return redirect(url_for("list_flashcards"))
    cards = json.loads(note["flashcards_json"] or "[]")
    return render_template("flashcard_detail.html", note=note, cards=cards)


@app.route("/api/notes/<int:note_id>/flashcards/generate", methods=["POST"])
@login_required
def api_generate_flashcards_for_note(note_id):
    """Lets a student add flashcards to a note AFTER the fact (if they skipped the
    yes/no prompt at generation time, or want a fresh deck)."""
    db = get_db()
    user = current_user()
    note = db.execute(
        "SELECT * FROM notes WHERE id = ? AND user_id = ?", (note_id, user["id"])
    ).fetchone()
    if not note:
        return jsonify({"error": "Note not found."}), 404
    if not user["flashcard_api_key"]:
        return jsonify({"error": "Add your Flashcard API key in Settings first."}), 400

    cards = generate_flashcards(user["flashcard_api_key"], note["summary"])
    db.execute("UPDATE notes SET flashcards_json = ? WHERE id = ?", (json.dumps(cards), note_id))
    db.commit()
    return jsonify({"flashcards": cards})


@app.route("/notes/<int:note_id>/delete", methods=["POST"])
@login_required
def delete_note(note_id):
    db = get_db()
    user = current_user()
    db.execute("DELETE FROM notes WHERE id = ? AND user_id = ?", (note_id, user["id"]))
    db.commit()
    flash("Note deleted.", "success")
    return redirect(url_for("list_notes"))


@app.route("/settings", methods=["GET", "POST"])
@login_required
def settings():
    db = get_db()
    user = current_user()

    if request.method == "POST":
        api_key = request.form.get("groq_api_key", "").strip()
        diagram_key = request.form.get("diagram_api_key", "").strip()
        flashcard_key = request.form.get("flashcard_api_key", "").strip()
        research_key = request.form.get("research_api_key", "").strip()
        db.execute(
            "UPDATE users SET groq_api_key = ?, diagram_api_key = ?, flashcard_api_key = ?, "
            "research_api_key = ? WHERE id = ?",
            (api_key, diagram_key, flashcard_key, research_key, user["id"]),
        )
        db.commit()
        flash("API keys saved.", "success")
        return redirect(url_for("settings"))

    return render_template("settings.html", user=user)


# ---------------------------------------------------------------------------
# Generation API (calls Groq using the user's own stored key)
# ---------------------------------------------------------------------------
def extract_json(text):
    """Groq sometimes wraps JSON in markdown fences despite instructions — strip them."""
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?", "", cleaned.strip())
    cleaned = re.sub(r"```$", "", cleaned.strip())
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        cleaned = match.group(0)
    return json.loads(cleaned)


EMPTY_VISUALS = {"diagrams": [], "charts": [], "tables": []}


def _safe_visuals_json(raw):
    """Parse a note's diagrams_json column defensively — old rows may not have it."""
    try:
        data = json.loads(raw or "{}")
    except (ValueError, TypeError):
        return dict(EMPTY_VISUALS)
    return {
        "diagrams": data.get("diagrams") or [],
        "charts": data.get("charts") or [],
        "tables": data.get("tables") or [],
    }


def call_groq(api_key, system_prompt, user_content, model, timeout=60):
    """Shared helper for calling the Groq chat completions endpoint.
    Returns (parsed_json_or_none, error_message_or_none).
    """
    try:
        resp = requests.post(
            GROQ_CHAT_URL,
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={
                "model": model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
                "temperature": 0.4,
            },
            timeout=timeout,
        )
    except requests.exceptions.RequestException as exc:
        return None, f"Couldn't reach Groq: {exc}"

    if resp.status_code == 401:
        return None, "Groq rejected that API key."
    if resp.status_code == 429:
        return None, "Groq's rate limit was hit. Wait a moment and try again."
    if resp.status_code != 200:
        return None, f"Groq returned an error ({resp.status_code})."

    data = resp.json()
    try:
        raw_content = data["choices"][0]["message"]["content"]
        return extract_json(raw_content), None
    except (KeyError, IndexError, ValueError, json.JSONDecodeError):
        return None, "Groq returned something Sagenote couldn't parse."


def generate_visuals(diagram_api_key, summary_text):
    """Call the user's second ('visual') Groq key to get back SVG diagram code and
    bar-chart/table DATA — never an actual generated image. Best-effort: returns
    EMPTY_VISUALS on any failure so a missing/broken second key never blocks note
    generation.
    """
    if not diagram_api_key:
        return dict(EMPTY_VISUALS)

    parsed, err = call_groq(
        diagram_api_key,
        DIAGRAM_SYSTEM_PROMPT,
        [{"type": "text", "text": summary_text or "No summary text was available."}],
        DIAGRAM_MODEL,
    )
    if err or not parsed:
        return dict(EMPTY_VISUALS)

    diagrams, charts, tables = [], [], []
    for d in (parsed.get("diagrams") or [])[:2]:
        svg = (d.get("svg") or "").strip()
        if svg.startswith("<svg"):
            svg = re.sub(r"<script.*?</script>", "", svg, flags=re.IGNORECASE | re.DOTALL)
            diagrams.append({"title": d.get("title") or "Diagram", "svg": svg})
    for c in (parsed.get("charts") or [])[:2]:
        labels = c.get("labels") or []
        values = c.get("values") or []
        if labels and values and len(labels) == len(values):
            try:
                values = [float(v) for v in values]
            except (TypeError, ValueError):
                continue
            charts.append({"title": c.get("title") or "Chart", "labels": labels, "values": values})
    for t in (parsed.get("tables") or [])[:2]:
        headers = t.get("headers") or []
        rows = t.get("rows") or []
        if headers and rows:
            tables.append({"title": t.get("title") or "Table", "headers": headers, "rows": rows})

    return {"diagrams": diagrams, "charts": charts, "tables": tables}


def generate_flashcards(flashcard_api_key, summary_text, min_cards=6, max_cards=10):
    """Call the user's THIRD ('flashcard') Groq key. Kept fully separate from the
    text/quiz key and the diagram key — its own API key, its own prompt, its own
    section in the UI. Best-effort: returns [] on any failure.
    """
    if not flashcard_api_key:
        return []

    prompt = FLASHCARD_SYSTEM_PROMPT.replace("{min_cards}", str(min_cards)).replace("{max_cards}", str(max_cards))
    parsed, err = call_groq(
        flashcard_api_key,
        prompt,
        [{"type": "text", "text": summary_text or "No summary text was available."}],
        FLASHCARD_MODEL,
    )
    if err or not parsed:
        return []

    cards = []
    for c in (parsed.get("flashcards") or [])[:max_cards]:
        front = (c.get("front") or "").strip()
        back = (c.get("back") or "").strip()
        if front and back:
            cards.append({"front": front, "back": back})
    return cards


def call_groq_research(api_key, system_prompt, user_content, timeout=90):
    """Calls Groq with the 'compound' web-searching model for the 4th (research) key,
    falling back to a plain text model if the account doesn't have compound-beta
    enabled or the call otherwise fails for a model-related reason.
    """
    parsed, err = call_groq(api_key, system_prompt, user_content, RESEARCH_MODEL, timeout=timeout)
    if err and ("error" in err.lower() or "returned" in err.lower()):
        parsed, err = call_groq(api_key, system_prompt, user_content, RESEARCH_MODEL_FALLBACK, timeout=timeout)
    return parsed, err


@app.route("/api/generate", methods=["POST"])
@login_required
def api_generate():
    user = current_user()
    api_key = user["groq_api_key"]
    if not api_key:
        return jsonify({"error": "Add your Groq API key in Settings before generating notes."}), 400

    payload = request.get_json(silent=True) or {}
    notes_text = (payload.get("text") or "").strip()
    images = payload.get("images") or []  # list of base64 data URLs

    # Quiz customisation: how many questions the student wants to attempt.
    try:
        quiz_count = int(payload.get("quiz_count", 5))
    except (TypeError, ValueError):
        quiz_count = 5
    quiz_count = max(1, min(quiz_count, 15))

    # Flashcards are opt-in per generation — the app asks the student first, and
    # only calls the third ("flashcard") Groq key if they said yes.
    want_flashcards = bool(payload.get("want_flashcards"))

    if not notes_text and not images:
        return jsonify({"error": "Paste some notes or attach a diagram image first."}), 400

    user_content = []
    prompt_text = notes_text if notes_text else "Please read and summarize the attached diagram."
    user_content.append({"type": "text", "text": prompt_text})
    for img in images[:4]:  # keep it reasonable
        user_content.append({"type": "image_url", "image_url": {"url": img}})

    model = VISION_MODEL if images else TEXT_MODEL
    system_prompt = SYSTEM_PROMPT.replace("{quiz_count}", str(quiz_count))

    parsed, err = call_groq(api_key, system_prompt, user_content, model)
    if err:
        status = 401 if "rejected" in err else (429 if "rate limit" in err else 502)
        return jsonify({"error": err}), status

    title = parsed.get("title") or "Untitled note"
    summary = parsed.get("summary") or ""
    quiz = (parsed.get("quiz") or [])[:quiz_count]

    # Second, independent Groq key (optional): generates SVG diagram code plus
    # bar-chart/table DATA — not a picture. The browser renders it with plain JS/SVG.
    visuals = generate_visuals(user["diagram_api_key"], summary)

    # Third, independent Groq key (optional, opt-in): flashcards. Only called if
    # the student said yes AND a flashcard key is configured.
    flashcards = []
    if want_flashcards:
        flashcards = generate_flashcards(user["flashcard_api_key"], summary)

    db = get_db()
    db.execute(
        "INSERT INTO notes (user_id, title, source_text, had_image, summary, quiz_json, "
        "diagrams_json, knowledge_json, flashcards_json, note_kind, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            user["id"],
            title,
            notes_text,
            1 if images else 0,
            summary,
            json.dumps(quiz),
            json.dumps(visuals),
            json.dumps([]),
            json.dumps(flashcards),
            "general",
            datetime.utcnow().isoformat(),
        ),
    )
    db.commit()
    note_id = db.execute("SELECT last_insert_rowid() id").fetchone()["id"]

    return jsonify({
        "id": note_id,
        "title": title,
        "summary": summary,
        "quiz_count": len(quiz),
        "visuals": visuals,
        "flashcards": flashcards,
        "flashcard_key_missing": want_flashcards and not user["flashcard_api_key"],
    })


@app.route("/api/generate/class-note", methods=["POST"])
@login_required
def api_generate_class_note():
    """Personalised Class -> Subject -> Topic notes for the Indian curriculum.
    Prefers the research (4th) key so the model can use Groq's web-aware
    'compound' model for fresher/more accurate curriculum content; falls back to
    the plain text (1st) key if no research key is configured.
    """
    user = current_user()
    research_key = user["research_api_key"]
    text_key = user["groq_api_key"]
    api_key = research_key or text_key
    if not api_key:
        return jsonify({"error": "Add a Groq API key in Settings before generating notes."}), 400

    payload = request.get_json(silent=True) or {}
    class_level = (payload.get("class_level") or "").strip()
    subject = (payload.get("subject") or "").strip()
    topic = (payload.get("topic") or "").strip()

    try:
        quiz_count = int(payload.get("quiz_count", 5))
    except (TypeError, ValueError):
        quiz_count = 5
    quiz_count = max(1, min(quiz_count, 15))
    want_flashcards = bool(payload.get("want_flashcards"))

    if not class_level or not subject or not topic:
        return jsonify({"error": "Enter a class, a subject, and a topic to fetch notes."}), 400

    user_content = [{
        "type": "text",
        "text": (
            f"Class / grade: {class_level}\n"
            f"Subject: {subject}\n"
            f"Topic: {topic}\n\n"
            "Research and write real, accurate, exam-relevant notes for this exact class, "
            "subject and topic as taught in India."
        ),
    }]

    if research_key:
        parsed, err = call_groq_research(research_key, PERSONALISED_NOTES_SYSTEM_PROMPT, user_content)
    else:
        parsed, err = call_groq(text_key, PERSONALISED_NOTES_SYSTEM_PROMPT, user_content, TEXT_MODEL, timeout=90)

    if err:
        status = 401 if "rejected" in err else (429 if "rate limit" in err else 502)
        return jsonify({"error": err}), status

    warning = (parsed.get("warning") or "").strip()
    if warning:
        return jsonify({"error": warning, "curriculum_mismatch": True}), 400

    title = parsed.get("title") or f"{subject} — {topic} (Class {class_level})"
    summary = parsed.get("summary") or ""
    quiz = (parsed.get("quiz") or [])[:quiz_count]
    extra_facts = parsed.get("extra_facts") or []

    diagrams, charts, tables = [], [], []
    for d in (parsed.get("diagrams") or [])[:2]:
        svg = (d.get("svg") or "").strip()
        if svg.startswith("<svg"):
            svg = re.sub(r"<script.*?</script>", "", svg, flags=re.IGNORECASE | re.DOTALL)
            diagrams.append({"title": d.get("title") or "Diagram", "svg": svg})
    for c in (parsed.get("charts") or [])[:2]:
        labels = c.get("labels") or []
        values = c.get("values") or []
        if labels and values and len(labels) == len(values):
            try:
                values = [float(v) for v in values]
            except (TypeError, ValueError):
                continue
            charts.append({"title": c.get("title") or "Chart", "labels": labels, "values": values})
    for t in (parsed.get("tables") or [])[:2]:
        headers = t.get("headers") or []
        rows = t.get("rows") or []
        if headers and rows:
            tables.append({"title": t.get("title") or "Table", "headers": headers, "rows": rows})
    visuals = {"diagrams": diagrams, "charts": charts, "tables": tables}

    flashcards = []
    if want_flashcards:
        flashcards = generate_flashcards(user["flashcard_api_key"], summary)

    db = get_db()
    db.execute(
        "INSERT INTO notes (user_id, title, source_text, had_image, summary, quiz_json, "
        "diagrams_json, knowledge_json, flashcards_json, extra_facts_json, note_kind, "
        "class_level, subject, topic, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            user["id"],
            title,
            f"[Personalised class note] Class {class_level} · {subject} · {topic}",
            0,
            summary,
            json.dumps(quiz),
            json.dumps(visuals),
            json.dumps([]),
            json.dumps(flashcards),
            json.dumps(extra_facts),
            "class",
            class_level,
            subject,
            topic,
            datetime.utcnow().isoformat(),
        ),
    )
    db.commit()
    note_id = db.execute("SELECT last_insert_rowid() id").fetchone()["id"]

    return jsonify({
        "id": note_id,
        "title": title,
        "summary": summary,
        "quiz_count": len(quiz),
        "visuals": visuals,
        "flashcards": flashcards,
        "extra_facts": extra_facts,
        "flashcard_key_missing": want_flashcards and not user["flashcard_api_key"],
    })


@app.route("/api/notes/<int:note_id>/expand", methods=["POST"])
@login_required
def api_expand_knowledge(note_id):
    """'Expand the knowledge' — every click asks Groq for a few more facts about the
    note's topic that haven't been shown yet, and appends them to a running list.
    """
    db = get_db()
    user = current_user()
    note = db.execute(
        "SELECT * FROM notes WHERE id = ? AND user_id = ?", (note_id, user["id"])
    ).fetchone()
    if not note:
        return jsonify({"error": "Note not found."}), 404

    api_key = user["groq_api_key"]
    if not api_key:
        return jsonify({"error": "Add your Groq API key in Settings first."}), 400

    existing = json.loads(note["knowledge_json"] or "[]")
    prompt = (
        f"Note title: {note['title']}\n\n"
        f"Existing summary:\n{note['summary']}\n\n"
        f"Extra-knowledge points already given so far ({len(existing)}):\n"
        + ("\n".join(f"- {p}" for p in existing) if existing else "(none yet)")
    )
    parsed, err = call_groq(
        api_key, KNOWLEDGE_SYSTEM_PROMPT, [{"type": "text", "text": prompt}], TEXT_MODEL
    )
    if err:
        status = 401 if "rejected" in err else (429 if "rate limit" in err else 502)
        return jsonify({"error": err}), status

    new_points = [p for p in (parsed.get("points") or []) if p and p not in existing]
    updated = existing + new_points

    db.execute("UPDATE notes SET knowledge_json = ? WHERE id = ?", (json.dumps(updated), note_id))
    db.commit()

    return jsonify({"knowledge": updated, "added": new_points})


# ---------------------------------------------------------------------------
# PDF export — bundles the summary, diagrams/charts/tables, extra knowledge,
# and the quiz (as a clearly separate answer-key section) into one downloadable PDF.
# ---------------------------------------------------------------------------
def _esc(text):
    """Escape a plain string for safe use inside a reportlab Paragraph."""
    return (text or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _summary_flowables(summary_text, styles):
    flowables = []
    bullet_items = []

    def flush():
        nonlocal bullet_items
        if bullet_items:
            flowables.append(ListFlowable(bullet_items, bulletType="bullet", start="circle"))
            bullet_items = []

    for raw_line in (summary_text or "").split("\n"):
        line = raw_line.strip()
        if line.startswith("## "):
            flush()
            flowables.append(Spacer(1, 4))
            flowables.append(Paragraph(_esc(line[3:]), styles["H4"]))
        elif line.startswith("- "):
            bullet_items.append(ListItem(Paragraph(_esc(line[2:]), styles["Body"])))
        elif line == "":
            flush()
        else:
            flush()
            flowables.append(Paragraph(_esc(line), styles["Body"]))
    flush()
    return flowables


def _bar_chart_drawing(chart):
    labels = [str(l)[:14] for l in (chart.get("labels") or [])]
    values = chart.get("values") or []
    drawing = Drawing(430, 230)
    bc = VerticalBarChart()
    bc.x, bc.y = 50, 40
    bc.height, bc.width = 160, 340
    bc.data = [values]
    bc.categoryAxis.categoryNames = labels
    bc.categoryAxis.labels.angle = 20
    bc.categoryAxis.labels.dy = -12
    bc.categoryAxis.labels.fontSize = 8
    bc.valueAxis.valueMin = 0
    bc.valueAxis.labels.fontSize = 8
    bc.bars[0].fillColor = colors.HexColor("#52704A")
    drawing.add(bc)
    return drawing


def _table_flowable(table):
    data = [table.get("headers") or []] + list(table.get("rows") or [])
    data = [[Paragraph(_esc(str(cell)), _table_cell_style()) for cell in row] for row in data]
    t = Table(data, hAlign="LEFT", repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DCE5CB")),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#D3C7B0")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#FBF9F3")]),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    return t


def _table_cell_style():
    styles = getSampleStyleSheet()
    return ParagraphStyle("Cell", parent=styles["Normal"], fontSize=9, leading=12)


def _diagram_drawing(svg_code):
    if not SVGLIB_AVAILABLE or not svg_code:
        return None
    try:
        drawing = svg2rlg(io.StringIO(svg_code))
        if drawing is None or not drawing.width or not drawing.height:
            return None
        target_width = 6.0 * inch
        scale = min(1.0, target_width / drawing.width)
        drawing.width *= scale
        drawing.height *= scale
        drawing.scale(scale, scale)
        return drawing
    except Exception:
        return None


def build_note_pdf(note, quiz, visuals, knowledge, extra_facts=None, flashcards=None):
    if not REPORTLAB_AVAILABLE:
        raise RuntimeError(
            "PDF export needs reportlab (and optionally svglib for diagrams). "
            "Run: pip install reportlab svglib"
        )
    extra_facts = extra_facts or []
    flashcards = flashcards or []

    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=LETTER,
        topMargin=0.75 * inch, bottomMargin=0.75 * inch,
        leftMargin=0.75 * inch, rightMargin=0.75 * inch,
        title=note["title"],
    )
    base = getSampleStyleSheet()
    styles = {
        "Title": ParagraphStyle("SageTitle", parent=base["Title"], textColor=colors.HexColor("#35492F"), fontSize=22, spaceAfter=4),
        "Meta": ParagraphStyle("SageMeta", parent=base["Normal"], textColor=colors.HexColor("#6B6656"), fontSize=9, spaceAfter=16),
        "H2": ParagraphStyle("SageH2", parent=base["Heading2"], textColor=colors.HexColor("#35492F"), fontSize=15, spaceBefore=14, spaceAfter=8),
        "H4": ParagraphStyle("SageH4", parent=base["Heading3"], textColor=colors.HexColor("#52704A"), fontSize=12.5, spaceBefore=10, spaceAfter=4),
        "Body": ParagraphStyle("SageBody", parent=base["Normal"], fontSize=10.3, leading=15),
    }

    story = [
        Paragraph(_esc(note["title"]), styles["Title"]),
        Paragraph(
            f"Generated {note['created_at'][:16].replace('T', ' ')} UTC &middot; Sagenote",
            styles["Meta"],
        ),
        Paragraph("Summary", styles["H2"]),
    ]
    story.extend(_summary_flowables(note["summary"], styles))

    if visuals["diagrams"] or visuals["charts"] or visuals["tables"]:
        story.append(Paragraph("Diagrams &amp; data", styles["H2"]))
        for d in visuals["diagrams"]:
            story.append(Paragraph(_esc(d.get("title") or "Diagram"), styles["H4"]))
            drawing = _diagram_drawing(d.get("svg", ""))
            if drawing is not None:
                story.append(drawing)
            else:
                story.append(Paragraph("(this diagram can be viewed inside the app)", styles["Body"]))
            story.append(Spacer(1, 10))
        for c in visuals["charts"]:
            story.append(Paragraph(_esc(c.get("title") or "Chart"), styles["H4"]))
            story.append(_bar_chart_drawing(c))
            story.append(Spacer(1, 10))
        for t in visuals["tables"]:
            story.append(Paragraph(_esc(t.get("title") or "Table"), styles["H4"]))
            story.append(_table_flowable(t))
            story.append(Spacer(1, 14))

    if extra_facts:
        story.append(Paragraph("Extra facts", styles["H2"]))
        items = [ListItem(Paragraph(_esc(p), styles["Body"])) for p in extra_facts]
        story.append(ListFlowable(items, bulletType="bullet", start="circle"))

    if knowledge:
        story.append(Paragraph("Extra knowledge", styles["H2"]))
        items = [ListItem(Paragraph(_esc(p), styles["Body"])) for p in knowledge]
        story.append(ListFlowable(items, bulletType="bullet", start="circle"))

    if flashcards:
        story.append(PageBreak())
        story.append(Paragraph("Flashcards", styles["H2"]))
        story.append(Paragraph("Kept as its own section, separate from the notes above.", styles["Meta"]))
        for i, c in enumerate(flashcards, start=1):
            story.append(Paragraph(f"{i}. {_esc(c.get('front', ''))}", styles["H4"]))
            story.append(Paragraph(_esc(c.get("back", "")), styles["Body"]))
            story.append(Spacer(1, 6))

    if quiz:
        story.append(PageBreak())
        story.append(Paragraph("Quiz — answer key", styles["H2"]))
        story.append(Paragraph("Kept as its own section, separate from the notes above.", styles["Meta"]))
        letters = ["A", "B", "C", "D", "E", "F"]
        for i, q in enumerate(quiz, start=1):
            story.append(Paragraph(f"{i}. {_esc(q.get('question', ''))}", styles["H4"]))
            answer_idx = q.get("answer_index", -1)
            for oi, opt in enumerate(q.get("options") or []):
                mark = " — correct" if oi == answer_idx else ""
                letter = letters[oi] if oi < len(letters) else str(oi + 1)
                story.append(Paragraph(f"{letter}. {_esc(opt)}{mark}", styles["Body"]))
            if q.get("explanation"):
                story.append(Paragraph(f"<i>{_esc(q['explanation'])}</i>", styles["Body"]))
            story.append(Spacer(1, 8))

    doc.build(story)
    return buf.getvalue()


@app.route("/notes/<int:note_id>/pdf")
@login_required
def download_pdf(note_id):
    db = get_db()
    user = current_user()
    note = db.execute(
        "SELECT * FROM notes WHERE id = ? AND user_id = ?", (note_id, user["id"])
    ).fetchone()
    if not note:
        abort(404)

    if not REPORTLAB_AVAILABLE:
        flash("PDF export needs reportlab installed: pip install reportlab svglib", "error")
        return redirect(url_for("view_note", note_id=note_id))

    quiz = json.loads(note["quiz_json"] or "[]")
    visuals = _safe_visuals_json(note["diagrams_json"])
    knowledge = json.loads(note["knowledge_json"] or "[]")
    extra_facts = json.loads(note["extra_facts_json"] or "[]") if "extra_facts_json" in note.keys() else []
    flashcards = json.loads(note["flashcards_json"] or "[]") if "flashcards_json" in note.keys() else []

    pdf_bytes = build_note_pdf(note, quiz, visuals, knowledge, extra_facts, flashcards)
    safe_name = re.sub(r"[^A-Za-z0-9_-]+", "_", note["title"]).strip("_")[:60] or "sagenote-note"

    return send_file(
        io.BytesIO(pdf_bytes),
        mimetype="application/pdf",
        as_attachment=True,
        download_name=f"{safe_name}.pdf",
    )


# ---------------------------------------------------------------------------
# Question Predictor — 4th Groq key. Give it one sample question paper for a
# subject, then a syllabus for an upcoming exam window, and it looks for
# patterns across both to guess likely questions. If the syllabus clearly
# doesn't match the sample paper's subject, it refuses to guess rather than
# making something up.
# ---------------------------------------------------------------------------
@app.route("/predictor")
@login_required
def predictor_home():
    db = get_db()
    user = current_user()
    rows = db.execute(
        "SELECT id, subject_hint, subject_detected, warning, exam_window, questions_json, created_at "
        "FROM predictions WHERE user_id = ? ORDER BY created_at DESC",
        (user["id"],),
    ).fetchall()
    past = []
    for r in rows:
        try:
            count = len(json.loads(r["questions_json"] or "[]"))
        except (ValueError, TypeError):
            count = 0
        past.append({
            "id": r["id"],
            "subject_hint": r["subject_hint"],
            "subject_detected": r["subject_detected"],
            "warning": r["warning"],
            "exam_window": r["exam_window"],
            "count": count,
            "created_at": r["created_at"],
        })
    return render_template(
        "predictor.html", has_research_key=bool(user["research_api_key"]), past=past
    )


@app.route("/predictor/<int:prediction_id>")
@login_required
def view_prediction(prediction_id):
    db = get_db()
    user = current_user()
    row = db.execute(
        "SELECT * FROM predictions WHERE id = ? AND user_id = ?", (prediction_id, user["id"])
    ).fetchone()
    if not row:
        flash("That prediction doesn't exist or isn't yours.", "error")
        return redirect(url_for("predictor_home"))
    questions = json.loads(row["questions_json"] or "[]")
    return render_template("prediction_detail.html", prediction=row, questions=questions)


@app.route("/api/predictor/analyse", methods=["POST"])
@login_required
def api_predictor_analyse():
    user = current_user()
    research_key = user["research_api_key"]
    if not research_key:
        return jsonify({"error": "Add your Question Predictor API key in Settings first."}), 400

    payload = request.get_json(silent=True) or {}
    subject_hint = (payload.get("subject_hint") or "").strip()
    sample_paper_text = (payload.get("sample_paper_text") or "").strip()
    syllabus_text = (payload.get("syllabus_text") or "").strip()
    exam_window = (payload.get("exam_window") or "").strip()

    if not sample_paper_text:
        return jsonify({"error": "Paste a sample/previous question paper first."}), 400
    if not syllabus_text:
        return jsonify({"error": "Paste the syllabus for the upcoming exam first."}), 400

    user_content = [{
        "type": "text",
        "text": (
            f"Subject (as stated by the student): {subject_hint or '(not given)'}\n\n"
            f"--- SAMPLE / PREVIOUS QUESTION PAPER ---\n{sample_paper_text}\n\n"
            f"--- UPCOMING EXAM SYLLABUS (window: {exam_window or 'not specified'}) ---\n{syllabus_text}"
        ),
    }]

    parsed, err = call_groq_research(research_key, QUESTION_PREDICTOR_SYSTEM_PROMPT, user_content)
    if err:
        status = 401 if "rejected" in err else (429 if "rate limit" in err else 502)
        return jsonify({"error": err}), status

    warning = (parsed.get("warning") or "").strip()
    subject_detected = parsed.get("subject_detected") or ""
    analysis_summary = parsed.get("analysis_summary") or ""
    questions = parsed.get("predicted_questions") or [] if not warning else []

    db = get_db()
    db.execute(
        "INSERT INTO predictions (user_id, subject_hint, sample_paper_text, syllabus_text, "
        "exam_window, subject_detected, analysis_summary, warning, questions_json, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            user["id"], subject_hint, sample_paper_text, syllabus_text, exam_window,
            subject_detected, analysis_summary, warning, json.dumps(questions),
            datetime.utcnow().isoformat(),
        ),
    )
    db.commit()
    prediction_id = db.execute("SELECT last_insert_rowid() id").fetchone()["id"]

    return jsonify({
        "id": prediction_id,
        "warning": warning,
        "subject_detected": subject_detected,
        "analysis_summary": analysis_summary,
        "questions": questions,
    })


@app.route("/api/predictor/<int:prediction_id>/to-quiz", methods=["POST"])
@login_required
def api_prediction_to_quiz(prediction_id):
    """Turns a set of predicted questions into a saved note with its own quiz —
    the 'question secret' section the student asked for: start a quiz, make
    notes, or make flashcards, all from the guessed questions."""
    db = get_db()
    user = current_user()
    row = db.execute(
        "SELECT * FROM predictions WHERE id = ? AND user_id = ?", (prediction_id, user["id"])
    ).fetchone()
    if not row:
        return jsonify({"error": "Prediction not found."}), 404

    questions = json.loads(row["questions_json"] or "[]")
    if not questions:
        return jsonify({"error": "No predicted questions to build from."}), 400

    payload = request.get_json(silent=True) or {}
    action = (payload.get("action") or "notes").strip()  # "notes" | "quiz" | "flashcards"

    lines = [f"Predicted exam questions for {row['subject_detected'] or row['subject_hint']}:"]
    for q in questions:
        lines.append(f"- ({q.get('topic', 'Topic')}, confidence: {q.get('confidence', 'medium')}) {q.get('question', '')}")
    source_text = "\n".join(lines)

    title = f"Predicted questions — {row['subject_detected'] or row['subject_hint'] or 'Exam'}"
    api_key = user["groq_api_key"]
    if not api_key:
        return jsonify({"error": "Add your Groq API key in Settings before making notes/quiz."}), 400

    quiz_count = 5 if action == "quiz" else 0
    system_prompt = SYSTEM_PROMPT.replace("{quiz_count}", str(max(quiz_count, 5)))
    parsed, err = call_groq(
        api_key, system_prompt,
        [{"type": "text", "text": source_text}],
        TEXT_MODEL,
    )
    if err:
        status = 401 if "rejected" in err else (429 if "rate limit" in err else 502)
        return jsonify({"error": err}), status

    summary = parsed.get("summary") or source_text
    quiz = parsed.get("quiz") or []

    flashcards = []
    if action == "flashcards":
        flashcards = generate_flashcards(user["flashcard_api_key"], summary)

    db.execute(
        "INSERT INTO notes (user_id, title, source_text, had_image, summary, quiz_json, "
        "diagrams_json, knowledge_json, flashcards_json, note_kind, created_at) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            user["id"], parsed.get("title") or title, source_text, 0, summary,
            json.dumps(quiz), json.dumps(dict(EMPTY_VISUALS)), json.dumps([]),
            json.dumps(flashcards), "predicted", datetime.utcnow().isoformat(),
        ),
    )
    db.commit()
    note_id = db.execute("SELECT last_insert_rowid() id").fetchone()["id"]

    return jsonify({"id": note_id, "action": action})


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    init_db()
    app.run(debug=True, port=5000)
