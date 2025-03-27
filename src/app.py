# app.py
from flask import Flask, render_template, request, flash, redirect, url_for, jsonify, session
import os
import tempfile
import time
import datetime
import json
import re
from werkzeug.utils import secure_filename
from soap_analysis import process_dental_record, analyze_subjective, analyze_objective, analyze_assessment, \
    analyze_plan, analyze_conversation, create_final_summary
from helpers import convert_markdown_to_html

app = Flask(__name__)
app.secret_key = "dental_soap_analyzer_secret_key"

# Configure upload folder
UPLOAD_FOLDER = os.path.join(os.getcwd(), 'uploads')
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 32 * 1024 * 1024  # Increase to 32MB

# Allowed file extensions
ALLOWED_EXTENSIONS = {'txt'}


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route('/')
def index():
    return render_template('index.templates')


@app.route('/analyzing_file', methods=['POST'])
def analyzing_file():
    """Display a loading page while the file is being analyzed"""
    if 'file' not in request.files:
        flash('No file part')
        return redirect(url_for('index'))

    file = request.files['file']

    if file.filename == '':
        flash('No selected file')
        return redirect(url_for('index'))

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        # Show the analyzing page with the filename
        return render_template('analyzing.templates', filename=filename, type='file')
    else:
        flash('Only .txt files are allowed')
        return redirect(url_for('index'))


@app.route('/analyzing_text', methods=['POST'])
def analyzing_text():
    """Display a loading page while the text is being analyzed"""
    text = request.form.get('text', '')

    if not text.strip():
        flash('Please enter some text to analyze')
        return redirect(url_for('index'))

    # Create a temporary file with a unique name
    with tempfile.NamedTemporaryFile(delete=False, suffix='.txt') as temp_file:
        temp_file_path = temp_file.name
        temp_file.write(text.encode('utf-8'))

    # Store the temp file path in a session
    filename = os.path.basename(temp_file_path)
    session['temp_file_path'] = temp_file_path

    # Show the analyzing page
    return render_template('analyzing.templates', filename=filename, type='text')


# Process dental record to get individual components
def process_dental_record_parts(file_path: str) -> dict:
    """
    Process a dental record text file and return all SOAP components separately.

    Args:
        file_path: Path to the text file containing the dental record

    Returns:
        Dictionary with all SOAP components
    """
    # Read the input file
    with open(file_path, 'r') as file:
        input_text = file.read()

    # Create initial state
    state = {"input_text": input_text}

    # Process each component
    subjective_result = analyze_subjective(state)
    state.update(subjective_result)

    objective_result = analyze_objective(state)
    state.update(objective_result)

    assessment_result = analyze_assessment(state)
    state.update(assessment_result)

    plan_result = analyze_plan(state)
    state.update(plan_result)

    conversation_result = analyze_conversation(state)
    state.update(conversation_result)

    # Format final summary for display
    has_conversation = (
            state.get('conversation_summary') and
            len(state.get('conversation_summary', '').strip()) > 10 and
            "limited" not in state.get('conversation_summary', '').lower() and
            "no personal" not in state.get('conversation_summary', '').lower()
    )

    # Return all components
    return {
        "subjective": state["subjective"],
        "objective": state["objective"],
        "assessment": state["assessment"],
        "plan": state["plan"],
        "conversation": state["conversation_summary"] if has_conversation else "",
        "final_summary": create_final_summary(state)["final_summary"]
    }


# Helper function to extract specific section from HTML
def extract_section_content(html_content, section_name):
    """Extract the content of a specific section from the HTML"""
    pattern = re.compile(f'<h2.*?>.*?{section_name}.*?</h2>(.*?)(?=<h2|$)', re.DOTALL | re.IGNORECASE)
    match = pattern.search(html_content)
    if match:
        return match.group(1).strip()
    return ""


# Update the get_results function in your app.py file

@app.route('/get_results/<type>/<filename>')
def get_results(type, filename):
    """Process the analysis and return results with editable sections"""
    try:
        if type == 'file':
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], secure_filename(filename))

            # Log this file in recent files
            with open(os.path.join(app.config['UPLOAD_FOLDER'], 'recent_files.txt'), 'a') as recents:
                recents.write(f"{filename},{time.time()}\n")
        else:  # type == 'text'
            filepath = session.get('temp_file_path')
            if not filepath:
                flash('Session expired or file not found')
                return redirect(url_for('index'))

            filename = "Pasted Text"

        # Process the file to get individual components
        components = process_dental_record_parts(filepath)

        # Convert each component to HTML
        subjective_html = convert_markdown_to_html(components["subjective"])
        objective_html = convert_markdown_to_html(components["objective"])
        assessment_html = convert_markdown_to_html(components["assessment"])
        plan_html = convert_markdown_to_html(components["plan"])

        # Handle conversation content if present
        conversation_html = ""
        conversation_raw = ""
        if components["conversation"]:
            conversation_html = convert_markdown_to_html(components["conversation"])
            conversation_raw = components["conversation"]

        # Store the components in the session for later use
        session['components'] = {
            'filepath': filepath,
            'filename': filename,
            'subjective': components["subjective"],
            'objective': components["objective"],
            'assessment': components["assessment"],
            'plan': components["plan"],
            'conversation': components["conversation"]
        }

        # Clean up temporary file if needed
        if type == 'text' and os.path.exists(filepath):
            # Don't delete yet as we might need it for editing
            pass

        return render_template(
            'result.templates',
            subjective_html=subjective_html,
            objective_html=objective_html,
            assessment_html=assessment_html,
            plan_html=plan_html,
            conversation_html=conversation_html,
            subjective_raw=components["subjective"],
            objective_raw=components["objective"],
            assessment_raw=components["assessment"],
            plan_raw=components["plan"],
            conversation_raw=conversation_raw,
            filename=filename,
            now=datetime.datetime.now()
        )
    except Exception as e:
        flash(f'Error processing {type}: {str(e)}')
        return redirect(url_for('index'))


@app.route('/save_edits', methods=['POST'])
def save_edits():
    """Save the edited SOAP components"""
    try:
        # Get the edited content from the form
        subjective = request.form.get('subjective', '')
        objective = request.form.get('objective', '')
        assessment = request.form.get('assessment', '')
        plan = request.form.get('plan', '')
        conversation = request.form.get('conversation', '')
        filename = request.form.get('filename', '')

        # Construct updated state
        components = {
            'subjective': subjective,
            'objective': objective,
            'assessment': assessment,
            'plan': plan,
            'conversation': conversation
        }

        # Convert each component to HTML
        subjective_html = convert_markdown_to_html(subjective)
        objective_html = convert_markdown_to_html(objective)
        assessment_html = convert_markdown_to_html(assessment)
        plan_html = convert_markdown_to_html(plan)

        # Handle conversation content if present
        conversation_html = ""
        if conversation:
            conversation_html = convert_markdown_to_html(conversation)

        # Save components if needed
        if 'save_to_file' in request.form:
            # Create a JSON file with the components
            save_path = os.path.join(app.config['UPLOAD_FOLDER'], f"{filename}_edited.json")
            with open(save_path, 'w') as f:
                json.dump(components, f, indent=2)
            flash(f"Edited SOAP analysis saved to {filename}_edited.json")

        return render_template(
            'result.templates',
            subjective_html=subjective_html,
            objective_html=objective_html,
            assessment_html=assessment_html,
            plan_html=plan_html,
            conversation_html=conversation_html,
            subjective_raw=subjective,
            objective_raw=objective,
            assessment_raw=assessment,
            plan_raw=plan,
            conversation_raw=conversation,
            filename=filename,
            now=datetime.datetime.now()
        )
    except Exception as e:
        flash(f'Error saving edits: {str(e)}')
        return redirect(url_for('index'))

@app.route('/recent_files')
def recent_files():
    """Get list of recent files for display on the index page"""
    recent_file_path = os.path.join(app.config['UPLOAD_FOLDER'], 'recent_files.txt')
    files = []

    if os.path.exists(recent_file_path):
        with open(recent_file_path, 'r') as f:
            lines = f.readlines()

        for line in lines:
            parts = line.strip().split(',')
            if len(parts) == 2:
                filename, timestamp = parts
                timestamp_float = float(timestamp)
                formatted_time = datetime.datetime.fromtimestamp(timestamp_float).strftime('%b %d, %Y %H:%M')
                files.append({
                    'name': filename,
                    'time': formatted_time
                })

        # Sort by most recent and take the top 5
        files = sorted(files, key=lambda x: x['time'], reverse=True)[:5]

    return files


@app.route('/download/<filename>')
def download(filename):
    """Download the raw markdown file"""
    from flask import Response

    if filename == "Pasted Text":
        # For pasted text, get the components from session
        components = session.get('components', {})
        if not components:
            flash('Session expired or no data available')
            return redirect(url_for('index'))

        # Create a formatted markdown document from components
        content = f"# SOAP DENTAL ANALYSIS\n\n"
        content += f"## SUBJECTIVE\n{components.get('subjective', '')}\n\n"
        content += f"## OBJECTIVE\n{components.get('objective', '')}\n\n"
        content += f"## ASSESSMENT\n{components.get('assessment', '')}\n\n"
        content += f"## PLAN\n{components.get('plan', '')}\n\n"

        if components.get('conversation'):
            content += f"## PERSONAL CONVERSATION\n{components.get('conversation', '')}\n\n"
    else:
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], secure_filename(filename))

        if not os.path.exists(filepath):
            flash('File not found')
            return redirect(url_for('index'))

        try:
            # Get the components either from session or by processing the file again
            components = session.get('components', {})
            if not components or components.get('filename') != filename:
                components = process_dental_record_parts(filepath)

            # Create a formatted markdown document from components
            content = f"# SOAP DENTAL ANALYSIS\n\n"
            content += f"## SUBJECTIVE\n{components.get('subjective', '')}\n\n"
            content += f"## OBJECTIVE\n{components.get('objective', '')}\n\n"
            content += f"## ASSESSMENT\n{components.get('assessment', '')}\n\n"
            content += f"## PLAN\n{components.get('plan', '')}\n\n"

            if components.get('conversation'):
                content += f"## PERSONAL CONVERSATION\n{components.get('conversation', '')}\n\n"
        except Exception as e:
            flash(f'Error processing file: {str(e)}')
            return redirect(url_for('index'))

    # Return as downloadable markdown file
    return Response(
        content,
        mimetype='text/markdown',
        headers={"Content-disposition": f"attachment; filename=soap_analysis_{filename}.md"}
    )


@app.route('/about')
def about():
    return render_template('about.templates')


@app.context_processor
def utility_processor():
    def get_recent_files():
        return recent_files()

    return {'get_recent_files': get_recent_files}


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)