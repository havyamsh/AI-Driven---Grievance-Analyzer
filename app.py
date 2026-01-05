from flask import Flask, request, jsonify, send_from_directory, render_template, send_file
from flask_cors import CORS
import spacy
import sqlite3
import os
from pathlib import Path  # Added for cross-platform path handling
import pytesseract
import fitz  # PyMuPDF
from PIL import Image
import io
import ollama
from werkzeug.utils import secure_filename
import logging
from datetime import datetime
from langdetect import detect
from deep_translator import GoogleTranslator
from io import BytesIO
import base64
from weasyprint import HTML  # Import weasyprint for PDF generation

# Set up logging
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

app = Flask(__name__, static_folder='static', template_folder='templates')
CORS(app, resources={
    r"/analyze": {
        "origins": ["http://localhost", "http://localhost:80", "http://localhost:5000"],
        "methods": ["POST", "OPTIONS"],
        "allow_headers": ["Content-Type"]
    },
    r"/submit_report": {
        "origins": ["http://localhost", "http://localhost:80", "http://localhost:5000"],
        "methods": ["POST"],
        "allow_headers": ["Content-Type"]
    },
    r"/get_cases": {
        "origins": ["http://localhost", "http://localhost:80", "http://localhost:5000"],
        "methods": ["GET"],
        "allow_headers": ["Content-Type"]
    },
    r"/reopen_case": {
        "origins": ["http://localhost", "http://localhost:80", "http://localhost:5000"],
        "methods": ["POST"],
        "allow_headers": ["Content-Type"]
    },
    r"/download_pdf/*": {
        "origins": ["http://localhost", "http://localhost:80", "http://localhost:5000"],
        "methods": ["GET"],
        "allow_headers": ["Content-Type"]
    },
    r"/print_pdf/*": {
        "origins": ["http://localhost", "http://localhost:80", "http://localhost:5000"],
        "methods": ["GET"],
        "allow_headers": ["Content-Type"]
    },
    r"/log_button_press": {
        "origins": ["http://localhost", "http://localhost:80", "http://localhost:5000"],
        "methods": ["POST"],
        "allow_headers": ["Content-Type"]
    }
})

app.config['UPLOAD_FOLDER'] = 'static/uploads'
app.config['GUIDANCE_FOLDER'] = 'guidance_history'
ALLOWED_EXTENSIONS = {'txt', 'pdf', 'jpg', 'jpeg', 'png'}

# SQLite database setup
DB_FILE = 'grievance.db'

# Language to font mapping (for CSS font-family names)
LANGUAGE_FONT_MAP = {
    'eng': 'Noto Sans',
    'te': 'Noto Sans Telugu',
    'hi': 'Noto Sans Devanagari',
    'ta': 'Noto Sans Tamil'
}

# Initialize the SQLite database and create/migrate the petitions and button_logs tables
def init_db():
    conn = sqlite3.connect(DB_FILE, timeout=10)
    cursor = conn.cursor()

    # Petitions table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS petitions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            petition TEXT NOT NULL,
            claims TEXT,
            guidance TEXT,
            assessment TEXT,
            status TEXT DEFAULT 'Pending',
            officer_report TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            language TEXT DEFAULT 'eng'
        )
    ''')

    cursor.execute("PRAGMA table_info(petitions)")
    columns = [col[1] for col in cursor.fetchall()]
    new_columns = [
        ("complainant_name", "TEXT DEFAULT 'Unknown'"),
        ("victim_name", "TEXT"),
        ("victim_photo_path", "TEXT"),
        ("evidence_photo_path", "TEXT"),
        ("evidence_pdf_path", "TEXT"),
        ("report_pdf_path", "TEXT"),
        ("updated_at", "TIMESTAMP"),
        ("reopened_at", "TIMESTAMP"),
        ("closed_at", "TIMESTAMP"),
        ("reopen_reason", "TEXT"),
        ("further_guidance_with_timestamps", "TEXT")
    ]

    current_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    for column_name, column_type in new_columns:
        if column_name not in columns:
            logger.debug(f"Adding column {column_name} to petitions table")
            cursor.execute(f"ALTER TABLE petitions ADD COLUMN {column_name} {column_type}")
            if column_name == "complainant_name":
                cursor.execute("UPDATE petitions SET complainant_name = 'Unknown' WHERE complainant_name IS NULL")
            elif column_name == "updated_at":
                cursor.execute("UPDATE petitions SET updated_at = ? WHERE updated_at IS NULL", (current_time,))

    # Button logs table
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS button_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            petition_id INTEGER,
            button_action TEXT NOT NULL,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (petition_id) REFERENCES petitions(id)
        )
    ''')

    conn.commit()
    conn.close()

init_db()

# Initialize NLP tools
nlp = spacy.load("en_core_web_sm")
pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'

# Configure Ollama client
ollama_client = ollama.Client(host="http://127.0.0.1:5001")

# Ensure upload and guidance folders exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['GUIDANCE_FOLDER'], exist_ok=True)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def extract_text_from_pdf(filepath):
    logger.debug(f"Extracting text from PDF: {filepath}")
    try:
        doc = fitz.open(filepath)
        text = ""
        for page in doc:
            page_text = page.get_text("text")
            if page_text.strip():
                text += page_text + "\n"
        if not text.strip():
            logger.debug("No text extracted directly; assuming scanned PDF and using OCR")
            for page in doc:
                pix = page.get_pixmap(matrix=fitz.Matrix(300/72, 300/72))
                img_bytes = pix.tobytes("png")
                img = Image.open(io.BytesIO(img_bytes))
                page_text = pytesseract.image_to_string(img, lang='eng+tel+hin+tam')
                text += page_text + "\n"
        doc.close()
        return text.strip()
    except Exception as e:
        logger.error(f"Error extracting text from PDF: {str(e)}")
        raise

def get_english_text(text):
    try:
        if not text or not isinstance(text, str):
            return text
        detected_lang = detect(text)
        logger.debug(f"Detected language: {detected_lang}")
        if detected_lang != 'en':
            translated = GoogleTranslator(source='auto', target='en').translate(text)
            logger.debug(f"Translated to English: {translated}")
            return translated
        return text
    except Exception as e:
        logger.error(f"Error translating text: {str(e)}")
        return text  # Fallback to original if translation fails

def analyze_petition(text, lang='eng'):
    logger.debug(f"Analyzing petition in language: {lang}")
    try:
        prompt = (
            f"You are a police investigation assistant. Your task is to analyze a petition and provide a detailed investigation plan. "
            f"Analyze the following petition in {lang} and perform two tasks:\n"
            "1. Extract the main claims as concise points. Identify:\n"
            "   - What happened (e.g., 'Mobile phone stolen')\n"
            "   - Where it happened (e.g., 'Location: BMTC bus, MG Road to Indiranagar')\n"
            "   - When it happened (e.g., 'Time: 07/06/2025 at 5:30 PM')\n"
            "   - Any additional details like item specifics (e.g., 'Item: Samsung Galaxy S21, IMEI: 356789452013654')\n"
            "2. Provide a step-by-step, actionable investigation plan for a police officer to handle the case based on the claims. "
            "Each step must be specific, practical, and tailored to the incident (e.g., 'Check CCTV footage at MG Road bus stop at 5:30 PM on 07/06/2025'). "
            "Provide exactly 3 steps. Avoid vague suggestions like 'Investigate further.'\n"
            "Example:\n"
            "Petition: My bike was stolen from the Main Street parking lot on June 7 at 3 PM\n"
            "Claims: Bike stolen; Location: Main Street parking lot; Time: June 7 at 3 PM\n"
            "Guidance: Step 1: Visit the Main Street parking lot to check CCTV footage around 3 PM on June 7.\n"
            "Step 2: Interview witnesses present at the parking lot during the theft.\n"
            "Step 3: Coordinate with local bike shops to report the stolen bike description.\n"
            "Format your response exactly as:\n"
            "Claims: <claim 1>;<claim 2>;<claim 3>\n"
            "Guidance: Step 1: <step 1>\nStep 2: <step 2>\nStep 3: <step 3>\n"
            f"Petition: {text}"
        )
        logger.debug("Sending request to Ollama")
        response = ollama_client.generate(
            model='llama3.1',
            prompt=prompt
        )
        raw_response = response['response']
        logger.debug(f"Raw model response: {raw_response}")

        lines = raw_response.split('\n')
        claims_line = next((line for line in lines if line.startswith("Claims: ")), "Claims: No claims identified")
        guidance_lines = [line for line in lines if line.startswith("Step ")]

        logger.debug(f"Claims line: {claims_line}")
        logger.debug(f"Guidance lines: {guidance_lines}")

        claims = claims_line.replace("Claims: ", "").split(';') if claims_line.startswith("Claims: ") else ["No claims identified"]
        guidance = [line.split(": ", 1)[1] for line in guidance_lines if ": " in line]

        logger.debug(f"Parsed claims: {claims}")
        logger.debug(f"Parsed guidance: {guidance}")

        if not claims or "No claims identified" in claims:
            logger.warning("Model failed to extract claims")
            claims = ["Error: Model failed to extract claims"]
            guidance = ["Action: Check server logs for model output and adjust prompt if needed"]
        elif not guidance or len(guidance) < 3:
            logger.warning("Model failed to provide sufficient guidance steps")
            guidance = ["Action: Check server logs for model output and adjust prompt if needed"]

        return claims, [f"Action: {g}" for g in guidance if g.strip()]
    except Exception as e:
        logger.error(f"Error analyzing petition: {str(e)}")
        return ["Error: Unable to analyze petition"], [f"Action: Check server logs for error: {str(e)}"]

@app.route('/')
def index():
    return send_from_directory(app.static_folder, 'index.html')

@app.route('/dashboard')
def dashboard():
    return send_from_directory(app.static_folder, '/dashboard.html')

@app.route('/officer_report')
@app.route('/officer_report/<int:petition_id>')
def officer_report(petition_id=None):
    return render_template('officer_report.html', petition_id=petition_id if petition_id else 0)

@app.route('/analyze', methods=['POST', 'OPTIONS'])
def analyze():
    logger.debug("Received analyze request")

    if request.method == 'OPTIONS':
        logger.debug("Handling OPTIONS request")
        response = jsonify({})
        response.headers.add('Access-Control-Allow-Origin', request.headers.get('Origin'))
        response.headers.add('Access-Control-Allow-Methods', 'POST, OPTIONS')
        response.headers.add('Access-Control-Allow-Headers', 'Content-Type')
        return response, 200

    original_text = ""
    original_lang = "eng"
    complainant_name = ""

    if request.is_json:
        data = request.get_json()
        logger.debug(f"Received JSON data: {data}")
        original_text = data.get('petition', '')
        original_lang = data.get('language', 'eng')
        complainant_name = data.get('complainant_name', '')
    else:
        original_lang = request.form.get('language', 'eng')
        complainant_name = request.form.get('complainant_name', '')
        if 'file' in request.files:
            file = request.files['file']
            if file and allowed_file(file.filename):
                filename = secure_filename(file.filename)
                filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
                file.save(filepath)
                if filename.lower().endswith('.pdf'):
                    original_text = extract_text_from_pdf(filepath)
                else:
                    with open(filepath, 'r', encoding='utf-8') as f:
                        original_text = f.read()
        else:
            original_text = request.form.get('petition', '')

    if not original_text.strip():
        logger.warning("No petition text provided")
        return jsonify({"error": "No petition text provided."}), 400
    if not complainant_name.strip():
        logger.warning("No complainant name provided")
        return jsonify({"error": "Complainant name is required."}), 400

    try:
        # Step 1: Detect language (for storage and font selection)
        try:
            detected_lang = detect(original_text)
            if detected_lang in ['te', 'hi', 'ta', 'kn', 'ml']:  # Add more Indian languages if needed
                original_lang = detected_lang
            logger.debug(f"Detected language: {detected_lang} → stored as {original_lang}")
        except:
            detected_lang = original_lang
            logger.warning("Language detection failed, using provided/fallback language")

        # Step 2: Translate to English for reliable LLM analysis
        if original_lang != 'eng':
            try:
                english_text = GoogleTranslator(source='auto', target='en').translate(original_text)
                logger.debug("Successfully translated petition to English for analysis")
            except Exception as trans_err:
                logger.error(f"Translation failed: {trans_err}. Falling back to original text.")
                english_text = original_text  # Fallback: use original if translation fails
        else:
            english_text = original_text

        # Step 3: Analyze using English text (LLM performs best in English)
        claims, guidance = analyze_petition(english_text, lang='eng')

        # Optional: Add "Action:" prefix if not already present (makes UI consistent)
        guidance = [g if g.startswith("Action:") else f"Action: {g}" for g in guidance]

        assessment = "Response requires verification of claims and evidence collection."
        status = "Pending"

        logger.debug("Saving to database")
        conn = sqlite3.connect(DB_FILE, timeout=10)
        cursor = conn.cursor()
        insert_query = """
            INSERT INTO petitions 
            (petition, complainant_name, claims, guidance, assessment, status, language, updated_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """
        current_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        cursor.execute(insert_query, (
            original_text,          # Store original (native script) text
            complainant_name,
            ';'.join(claims),
            ';'.join(guidance),
            assessment,
            status,
            original_lang,          # Store detected/original language for fonts
            current_time
        ))
        petition_id = cursor.lastrowid
        conn.commit()
        cursor.close()
        conn.close()

        # Save guidance with timestamps
        with open(os.path.join(app.config['GUIDANCE_FOLDER'], f'guidance_{petition_id}.txt'), 'w', encoding='utf-8') as f:
            for g in guidance:
                f.write(f"{current_time}: {g}\n")

        response = jsonify({
            "petition_id": petition_id,
            "claims": claims,
            "guidance": guidance,
            "assessment": assessment,
            "status": status
        })
        response.headers.add('Access-Control-Allow-Origin', request.headers.get('Origin'))
        return response

    except Exception as e:
        logger.error(f"General error in analyze: {str(e)}")
        return jsonify({"error": str(e)}), 500
@app.route('/submit_report', methods=['POST'])
def submit_report():
    logger.debug("Received submit_report request")
    petition_id = request.form.get('petition_id', type=int)
    report_text = request.form.get('report', '').strip()
    report_pdf = request.files.get('report_pdf')
    status = request.form.get('status')
    victim_name = request.form.get('victim_name', '')
    victim_photo = request.files.get('victim_photo')
    evidence_photo = request.files.get('evidence_photo')
    evidence_pdf = request.files.get('evidence_pdf')

    if not report_text and not (report_pdf and report_pdf.filename and allowed_file(report_pdf.filename)):
        return jsonify({"error": "Officer report (either text or PDF) is required."}), 400
    if not status:
        return jsonify({"error": "Status is required."}), 400

    report = report_text
    report_pdf_path = None
    victim_photo_path = None
    evidence_photo_path = None
    evidence_pdf_path = None

    try:
        # ------------------- Handle report PDF -------------------
        if report_pdf and report_pdf.filename and allowed_file(report_pdf.filename):
            filename = secure_filename(f"report_pdf_{petition_id}_{report_pdf.filename}")
            report_pdf_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            report_pdf.save(report_pdf_path)
            logger.debug(f"Report PDF saved at: {report_pdf_path}")

            report = extract_text_from_pdf(report_pdf_path)
            if not report.strip():
                return jsonify({"error": "Failed to extract text from the uploaded report PDF."}), 400

        # ------------------- Translate officer report to English -------------------
        if report:
            try:
                detected_lang = detect(report)
                if detected_lang != 'en':
                    report_english = GoogleTranslator(source='auto', target='en').translate(report)
                    logger.debug(f"Officer report translated from {detected_lang} to English")
                    report = report_english
                else:
                    logger.debug("Officer report is already in English")
            except Exception as trans_err:
                logger.warning(f"Translation failed for officer report: {trans_err}. Using original text.")
                # Fallback: keep original if translation fails
                pass

        if not report.strip():
            return jsonify({"error": "Officer report cannot be empty after extraction/translation."}), 400

        # ------------------- Save photos and PDFs -------------------
        if victim_photo and victim_photo.filename and allowed_file(victim_photo.filename):
            filename = secure_filename(f"victim_photo_{petition_id}_{victim_photo.filename}")
            victim_photo_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            victim_photo.save(victim_photo_path)
            logger.debug(f"Victim photo saved at: {victim_photo_path}")

        if evidence_photo and evidence_photo.filename and allowed_file(evidence_photo.filename):
            filename = secure_filename(f"evidence_photo_{petition_id}_{evidence_photo.filename}")
            evidence_photo_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            evidence_photo.save(evidence_photo_path)
            logger.debug(f"Evidence photo saved at: {evidence_photo_path}")

        if evidence_pdf and evidence_pdf.filename and allowed_file(evidence_pdf.filename):
            filename = secure_filename(f"evidence_pdf_{petition_id}_{evidence_pdf.filename}")
            evidence_pdf_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            evidence_pdf.save(evidence_pdf_path)
            logger.debug(f"Evidence PDF saved at: {evidence_pdf_path}")

        # ------------------- Update database -------------------
        conn = sqlite3.connect(DB_FILE, timeout=10)
        cursor = conn.cursor()
        current_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')

        closed_at = current_time if status == "Closed" else None

        update_query = """UPDATE petitions 
                         SET officer_report = ?, status = ?, updated_at = ?, 
                             victim_name = ?, victim_photo_path = ?, evidence_photo_path = ?, 
                             evidence_pdf_path = ?, report_pdf_path = ?, closed_at = ?
                         WHERE id = ?"""
        cursor.execute(update_query, (report, status, current_time,
                                    victim_name, victim_photo_path, evidence_photo_path, 
                                    evidence_pdf_path, report_pdf_path, closed_at, petition_id))
        conn.commit()

        # ------------------- Generate further guidance (if not closed) -------------------
        further_guidance = None
        if status == "Closed":
            cursor.execute("SELECT guidance FROM petitions WHERE id = ?", (petition_id,))
            guidance = cursor.fetchone()[0]
            with open(os.path.join(app.config['GUIDANCE_FOLDER'], f'closed_guidance_{petition_id}.txt'), 'w', encoding='utf-8') as f:
                f.write(guidance)
        else:
            # Fetch original petition and claims
            cursor.execute("SELECT petition, claims FROM petitions WHERE id = ?", (petition_id,))
            petition_text, claims_text = cursor.fetchone()
            claims = claims_text.split(';') if claims_text else []

            # Generate further guidance using the translated English report
            further_guidance_response = ollama_client.generate(
                model='llama3.1',
                prompt=(
                    "You are a police investigation assistant. "
                    "Based on the original petition and this officer report (both in English), "
                    "identify remaining issues and provide detailed, specific, and actionable further guidance "
                    "for a police officer to continue handling the case.\n"
                    "The guidance must include practical steps tailored to the unresolved aspects, "
                    "such as interviewing additional individuals, checking CCTV footage, collecting more evidence, "
                    "or coordinating with other departments.\n"
                    "Do NOT provide vague suggestions like 'Investigate further.'\n\n"
                    "Example:\n"
                    "Petition: My bike was stolen from the Main Street parking lot on June 7 at 3 PM\n"
                    "Officer Report: Checked CCTV, no visuals\n"
                    "Guidance: Interview nearby shop owners to gather more witness statements;Check for recent bike theft patterns in the area;Post a notice in the community to alert residents about the theft\n\n"
                    "Format your response exactly as:\n"
                    "<step 1>;<step 2>;<step 3>\n"
                    f"Petition: {petition_text}\n"
                    f"Officer Report: {report}"
                )
            )['response']

            logger.debug(f"Raw further guidance response: {further_guidance_response}")

            # Parse steps
            further_guidance = [step.strip() for step in further_guidance_response.split(';') if step.strip()]
            further_guidance = [f"Action: {g}" for g in further_guidance]

            # Add timestamps
            timestamped_guidance = [f"{current_time}: {g}" for g in further_guidance]

            # Update DB with combined guidance
            cursor.execute("SELECT guidance, further_guidance_with_timestamps FROM petitions WHERE id = ?", (petition_id,))
            existing_guidance, existing_further_guidance = cursor.fetchone()

            updated_guidance = f"{existing_guidance};{';'.join(further_guidance)}" if existing_guidance else ';'.join(further_guidance)
            updated_further_guidance = f"{existing_further_guidance};{';'.join(timestamped_guidance)}" if existing_further_guidance else ';'.join(timestamped_guidance)

            cursor.execute("UPDATE petitions SET guidance = ?, further_guidance_with_timestamps = ? WHERE id = ?",
                          (updated_guidance, updated_further_guidance, petition_id))
            conn.commit()

            # Append to file
            with open(os.path.join(app.config['GUIDANCE_FOLDER'], f'guidance_{petition_id}.txt'), 'a', encoding='utf-8') as f:
                f.write('\n' + '\n'.join(timestamped_guidance))

        cursor.close()
        conn.close()

        # ------------------- Response -------------------
        response_data = {"message": "Report submitted successfully."}
        if further_guidance:
            response_data["further_guidance"] = timestamped_guidance

        response = jsonify(response_data)
        response.headers.add('Access-Control-Allow-Origin', request.headers.get('Origin'))
        return response

    except Exception as e:
        logger.error(f"Error in submit_report: {str(e)}")
        return jsonify({"error": str(e)}), 500
@app.route('/reopen_case', methods=['POST'])
def reopen_case():
    logger.debug("Received reopen_case request")
    petition_id = request.form.get('petition_id', type=int)
    reopen_reason = request.form.get('reopen_reason', '')

    # Validate petition_id
    if not petition_id:
        logger.warning("Petition ID is required for reopening case")
        return jsonify({"error": "Petition ID is required."}), 400

    # Handle reopen_reason to prevent NoneType errors
    if isinstance(reopen_reason, str):
        reopen_reason = reopen_reason.strip()
    else:
        reopen_reason = ''

    if not reopen_reason:
        logger.warning("Reason for reopening is required")
        return jsonify({"error": "Reason for reopening is required."}), 400

    try:
        conn = sqlite3.connect(DB_FILE, timeout=10)
        cursor = conn.cursor()

        # Check if the petition exists
        cursor.execute("SELECT id FROM petitions WHERE id = ?", (petition_id,))
        petition = cursor.fetchone()
        if not petition:
            cursor.close()
            conn.close()
            logger.warning(f"Petition ID {petition_id} not found")
            return jsonify({"error": "Petition not found."}), 404

        current_time = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        cursor.execute("UPDATE petitions SET status = ?, updated_at = ?, reopened_at = ?, reopen_reason = ?, closed_at = NULL WHERE id = ?",
                      ('Pending', current_time, current_time, reopen_reason, petition_id))
        conn.commit()
        cursor.close()
        conn.close()

        # Log the button press
        try:
            conn = sqlite3.connect(DB_FILE, timeout=10)
            cursor = conn.cursor()
            cursor.execute("INSERT INTO button_logs (petition_id, button_action) VALUES (?, ?)",
                          (petition_id, "Reopen Case"))
            conn.commit()
            cursor.close()
            conn.close()
        except Exception as e:
            logger.error(f"Error logging Reopen Case button press: {str(e)}")

        response = jsonify({"message": "Case reopened successfully."})
        response.headers.add('Access-Control-Allow-Origin', request.headers.get('Origin'))
        return response

    except Exception as e:
        logger.error(f"Error in reopen_case: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route('/get_cases', methods=['GET'])
def get_cases():
    logger.debug("Received get_cases request")
    try:
        conn = sqlite3.connect(DB_FILE, timeout=10)
        cursor = conn.cursor()
        cursor.execute("""
            SELECT id, petition, status, created_at, updated_at, reopened_at, language, 
                   complainant_name, victim_name, victim_photo_path, evidence_photo_path, 
                   evidence_pdf_path, report_pdf_path, claims, guidance, assessment, officer_report,
                   closed_at, reopen_reason, further_guidance_with_timestamps 
            FROM petitions 
            ORDER BY created_at DESC
        """)
        cases = cursor.fetchall()

        # Fetch button logs for each petition
        button_logs = {}
        cursor.execute("SELECT petition_id, button_action, timestamp FROM button_logs ORDER BY timestamp DESC")
        logs = cursor.fetchall()
        for log in logs:
            petition_id = log[0]
            if petition_id not in button_logs:
                button_logs[petition_id] = []
            button_logs[petition_id].append({"action": log[1], "timestamp": str(log[2])})

        cursor.close()
        conn.close()

        cases_dict = [
            {
                "id": case[0],
                "petition": case[1],
                "status": case[2],
                "created_at": str(case[3]),
                "updated_at": str(case[4]),
                "reopened_at": str(case[5]) if case[5] else None,
                "language": case[6],
                "complainant_name": case[7],
                "victim_name": case[8],
                "victim_photo_path": case[9],
                "evidence_photo_path": case[10],
                "evidence_pdf_path": case[11],
                "report_pdf_path": case[12],
                "claims": case[13].split(';') if case[13] else [],
                "guidance": case[14].split(';') if case[14] else [],
                "assessment": case[15],
                "officer_report": case[16],
                "closed_at": str(case[17]) if case[17] else None,
                "reopen_reason": case[18],
                "further_guidance_with_timestamps": case[19].split(';') if case[19] else [],
                "button_logs": button_logs.get(case[0], [])
            } for case in cases
        ]

        response = jsonify(cases_dict)
        response.headers.add('Access-Control-Allow-Origin', request.headers.get('Origin'))
        return response
    except Exception as e:
        logger.error(f"Error in get_cases: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route('/log_button_press', methods=['POST'])
def log_button_press():
    logger.debug("Received log_button_press request")
    petition_id = request.form.get('petition_id', type=int)
    button_action = request.form.get('button_action', '').strip()

    if not button_action:
        return jsonify({"error": "Button action is required."}), 400

    try:
        conn = sqlite3.connect(DB_FILE, timeout=10)
        cursor = conn.cursor()
        cursor.execute("INSERT INTO button_logs (petition_id, button_action) VALUES (?, ?)",
                      (petition_id, button_action))
        conn.commit()
        cursor.close()
        conn.close()

        response = jsonify({"message": "Button press logged successfully."})
        response.headers.add('Access-Control-Allow-Origin', request.headers.get('Origin'))
        return response
    except Exception as e:
        logger.error(f"Error in log_button_press: {str(e)}")
        return jsonify({"error": str(e)}), 500

def generate_pdf(petition_data):
    # HTML template for the PDF
    html_content = f"""
    <!DOCTYPE html>
    <html>
    <head>
        <link rel="preconnect" href="https://fonts.googleapis.com">
        <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
        <link href="https://fonts.googleapis.com/css2?family=Noto+Sans+Devanagari:wght@100..900&family=Noto+Sans+Tamil:wght@100..900&family=Noto+Sans+Telugu:wght@100..900&family=Noto+Sans:ital,wght@0,100..900;1,100..900&display=swap" rel="stylesheet">
        <style>
            body {{
                font-family: "Noto Sans", sans-serif;
                margin: 40px;
                color: #1f2937;
            }}
            .petition-text {{
                font-family: "{LANGUAGE_FONT_MAP.get(petition_data['language'], 'Noto Sans')}", sans-serif;
                font-size: 10pt;
            }}
            .label {{
                font-family: "Noto Sans", sans-serif;
                font-size: 12pt;
                font-weight: bold;
            }}
            .english-text {{
                font-family: "Noto Sans", sans-serif;
                font-size: 10pt;
            }}
            img {{
                max-width: 200px;
                height: auto;
            }}
        </style>
    </head>
    <body>
        <h1>Petition Report - ID {petition_data['id']}</h1>
        <p class="label">Petition:</p>
        <p class="petition-text">{petition_data['petition'] or 'Not specified'}</p>

        <p class="label">Officer Report:</p>
        <p class="english-text">{petition_data['officer_report'] or 'Not specified'}</p>

        <p class="label">Reopen Reason:</p>
        <p class="english-text">{petition_data['reopen_reason'] or 'Not specified'}</p>

        <p class="label">Complainant:</p>
        <p class="english-text">{petition_data['complainant_name'] or 'Not specified'}</p>

        <p class="label">Victim:</p>
        <p class="english-text">{petition_data['victim_name'] or 'Not specified'}</p>

        <p class="label">Claims:</p>
        <p class="english-text">{'; '.join(petition_data['claims']) if petition_data['claims'] else 'None'}</p>

        <p class="label">Guidance:</p>
        <p class="english-text">{'; '.join(petition_data['guidance']) if petition_data['guidance'] else 'None'}</p>

        <p class="label">Assessment:</p>
        <p class="english-text">{petition_data['assessment'] or 'Not specified'}</p>

        <p class="label">Status:</p>
        <p class="english-text">{petition_data['status'] or 'Not specified'}</p>

        <p class="label">Created At:</p>
        <p class="english-text">{petition_data['created_at']}</p>
    """

    # Further Guidance
    if petition_data['further_guidance_with_timestamps']:
        html_content += """
        <p class="label">Further Guidance:</p>
        """
        for fg in petition_data['further_guidance_with_timestamps']:
            html_content += f'<p class="english-text">{fg}</p>'

    # Optional fields
    if petition_data['updated_at']:
        html_content += f"""
        <p class="label">Updated At:</p>
        <p class="english-text">{petition_data['updated_at']}</p>
        """
    if petition_data['closed_at']:
        html_content += f"""
        <p class="label">Closed At:</p>
        <p class="english-text">{petition_data['closed_at']}</p>
        """
    if petition_data['reopened_at']:
        html_content += f"""
        <p class="label">Reopened At:</p>
        <p class="english-text">{petition_data['reopened_at']}</p>
        """

    # Add images
    if petition_data['victim_photo_path'] and os.path.exists(petition_data['victim_photo_path']):
        html_content += f"""
        <p class="label">Victim Photo:</p>
        <img src="file://{petition_data['victim_photo_path']}" alt="Victim Photo">
        """
    if petition_data['evidence_photo_path'] and os.path.exists(petition_data['evidence_photo_path']):
        html_content += f"""
        <p class="label">Evidence Photo:</p>
        <img src="file://{petition_data['evidence_photo_path']}" alt="Evidence Photo">
        """
    if petition_data['evidence_pdf_path'] and os.path.exists(petition_data['evidence_pdf_path']):
        html_content += f"""
        <p class="label">Evidence PDF:</p>
        <p class="english-text">{petition_data['evidence_pdf_path']}</p>
        """
    if petition_data['report_pdf_path'] and os.path.exists(petition_data['report_pdf_path']):
        html_content += f"""
        <p class="label">Report PDF:</p>
        <p class="english-text">{petition_data['report_pdf_path']}</p>
        """

    html_content += """
    </body>
    </html>
    """

    # Generate PDF with weasyprint
    buffer = BytesIO()
    try:
        HTML(string=html_content).write_pdf(buffer)
        logger.info(f"Successfully generated PDF for petition ID {petition_data['id']}")
    except Exception as e:
        logger.error(f"Error generating PDF with weasyprint: {str(e)}")
        raise
    buffer.seek(0)
    return buffer

@app.route('/download_pdf/<int:petition_id>', methods=['GET'])
def download_pdf(petition_id):
    # Log the button press
    try:
        conn = sqlite3.connect(DB_FILE, timeout=10)
        cursor = conn.cursor()
        cursor.execute("INSERT INTO button_logs (petition_id, button_action) VALUES (?, ?)",
                      (petition_id, "Download PDF"))
        conn.commit()
        cursor.close()
        conn.close()
    except Exception as e:
        logger.error(f"Error logging Download PDF button press: {str(e)}")

    logger.debug(f"Received download_pdf request for petition ID: {petition_id}")

    try:
        # Fetch the petition data
        conn = sqlite3.connect(DB_FILE, timeout=10)
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM petitions WHERE id = ?", (petition_id,))
        petition = cursor.fetchone()
        cursor.close()
        conn.close()

        if not petition:
            logger.warning(f"Petition ID {petition_id} not found in database")
            return jsonify({"error": "Petition not found."}), 404

        # Map petition data to dictionary
        petition_data = {
            "id": petition[0],
            "petition": petition[1],
            "claims": petition[2].split(';') if petition[2] else [],
            "guidance": petition[3].split(';') if petition[3] else [],
            "assessment": petition[4],
            "status": petition[5],
            "officer_report": petition[6],
            "created_at": petition[7],
            "language": petition[8],
            "complainant_name": petition[9],
            "victim_name": petition[10],
            "victim_photo_path": petition[11],
            "evidence_photo_path": petition[12],
            "evidence_pdf_path": petition[13],
            "report_pdf_path": petition[14],
            "updated_at": petition[15],
            "reopened_at": petition[16],
            "closed_at": petition[17],
            "reopen_reason": petition[18],
            "further_guidance_with_timestamps": petition[19].split(';') if petition[19] else []
        }

        # Generate the PDF using weasyprint
        buffer = generate_pdf(petition_data)

        # Send the PDF as a response
        response = send_file(
            buffer,
            as_attachment=True,
            download_name=f'petition_{petition_id}.pdf',
            mimetype='application/pdf'
        )
        response.headers.add('Access-Control-Allow-Origin', request.headers.get('Origin'))
        return response

    except Exception as e:
        logger.error(f"Error in download_pdf: {str(e)}")
        return jsonify({"error": str(e)}), 500

@app.route('/print_pdf/<int:petition_id>', methods=['GET'])
def print_pdf(petition_id):
    # Log the button press
    try:
        conn = sqlite3.connect(DB_FILE, timeout=10)
        cursor = conn.cursor()
        cursor.execute("INSERT INTO button_logs (petition_id, button_action) VALUES (?, ?)",
                      (petition_id, "Print PDF"))
        conn.commit()
        cursor.close()
        conn.close()
    except Exception as e:
        logger.error(f"Error logging Print PDF button press: {str(e)}")

    logger.debug(f"Received print_pdf request for petition ID: {petition_id}")

    try:
        # Fetch the petition data
        conn = sqlite3.connect(DB_FILE, timeout=10)
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM petitions WHERE id = ?", (petition_id,))
        petition = cursor.fetchone()
        cursor.close()
        conn.close()

        if not petition:
            logger.warning(f"Petition ID {petition_id} not found in database")
            return jsonify({"error": "Petition not found."}), 404

        # Map petition data to dictionary
        petition_data = {
            "id": petition[0],
            "petition": petition[1],
            "claims": petition[2].split(';') if petition[2] else [],
            "guidance": petition[3].split(';') if petition[3] else [],
            "assessment": petition[4],
            "status": petition[5],
            "officer_report": petition[6],
            "created_at": petition[7],
            "language": petition[8],
            "complainant_name": petition[9],
            "victim_name": petition[10],
            "victim_photo_path": petition[11],
            "evidence_photo_path": petition[12],
            "evidence_pdf_path": petition[13],
            "report_pdf_path": petition[14],
            "updated_at": petition[15],
            "reopened_at": petition[16],
            "closed_at": petition[17],
            "reopen_reason": petition[18],
            "further_guidance_with_timestamps": petition[19].split(';') if petition[19] else []
        }

        # Generate the PDF using weasyprint
        buffer = generate_pdf(petition_data)

        # Encode the PDF as Base64 to embed in HTML
        buffer.seek(0)  # Reset buffer position to the beginning
        pdf_base64 = base64.b64encode(buffer.getvalue()).decode('utf-8')
        pdf_data_url = f"data:application/pdf;base64,{pdf_base64}"

        # Serve an HTML page with the PDF embedded as a Base64 data URL
        html_content = f"""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Print Petition {petition_id}</title>
            <style>
                body {{ margin: 0; overflow: hidden; }}
                object {{ width: 100vw; height: 100vh; }}
            </style>
        </head>
        <body>
            <object data="{pdf_data_url}" type="application/pdf" width="100%" height="100%">
                <p>Your browser does not support PDFs. 
                   <a href="{pdf_data_url}" download="petition_{petition_id}.pdf">Download PDF</a> instead.</p>
            </object>
            <script>
                window.onload = function() {{
                    window.print();
                }};
                window.onafterprint = function() {{
                    // Redirect back to dashboard after printing
                    window.location.href = '/dashboard';
                }};
            </script>
        </body>
        </html>
        """

        return html_content

    except Exception as e:
        logger.error(f"Error in print_pdf: {str(e)}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)