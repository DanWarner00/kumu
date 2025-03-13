# app.py
from flask import Flask, render_template, request, flash, redirect, url_for
import os
import tempfile
import time
import datetime
from werkzeug.utils import secure_filename
from soap_analysis import process_dental_record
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
    return render_template('index.html')


@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        flash('No file part')
        return redirect(request.url)

    file = request.files['file']

    if file.filename == '':
        flash('No selected file')
        return redirect(url_for('index'))

    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        try:
            # Process the file directly and redirect to the result page
            result = process_dental_record(filepath)

            # Convert markdown to HTML for better display
            html_result = convert_markdown_to_html(result)

            # Log this file in recent files
            with open(os.path.join(app.config['UPLOAD_FOLDER'], 'recent_files.txt'), 'a') as recents:
                recents.write(f"{filename},{time.time()}\n")

            return render_template(
                'result.html',
                result=html_result,
                filename=filename,
                raw_markdown=result,
                now=datetime.datetime.now()
            )
        except Exception as e:
            flash(f'Error processing file: {str(e)}')
            return redirect(url_for('index'))
    else:
        flash('Only .txt files are allowed')
        return redirect(url_for('index'))


@app.route('/analyze_text', methods=['POST'])
def analyze_text():
    text = request.form.get('text', '')

    if not text.strip():
        flash('Please enter some text to analyze')
        return redirect(url_for('index'))

    with tempfile.NamedTemporaryFile(delete=False, suffix='.txt') as temp_file:
        temp_file_path = temp_file.name
        temp_file.write(text.encode('utf-8'))

    try:
        # Process the text using the SOAP analyzer
        result = process_dental_record(temp_file_path)

        # Clean up temporary file
        os.unlink(temp_file_path)

        # Convert markdown to HTML for better display
        html_result = convert_markdown_to_html(result)

        return render_template(
            'result.html',
            result=html_result,
            filename="Pasted Text",
            raw_markdown=result,
            now=datetime.datetime.now()
        )
    except Exception as e:
        # Clean up temporary file
        if os.path.exists(temp_file_path):
            os.unlink(temp_file_path)

        flash(f'Error processing text: {str(e)}')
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


@app.route('/analyze/<filename>')
def analyze(filename):
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], secure_filename(filename))

    if not os.path.exists(filepath):
        flash('File not found')
        return redirect(url_for('index'))

    try:
        result = process_dental_record(filepath)

        # Convert markdown to HTML for better display
        html_result = convert_markdown_to_html(result)

        return render_template(
            'result.html',
            result=html_result,
            filename=filename,
            raw_markdown=result,
            now=datetime.datetime.now()
        )
    except Exception as e:
        flash(f'Error processing file: {str(e)}')
        return redirect(url_for('index'))


@app.route('/download/<filename>')
def download(filename):
    """Download the raw markdown file"""
    from flask import Response

    filepath = os.path.join(app.config['UPLOAD_FOLDER'], secure_filename(filename))

    if not os.path.exists(filepath):
        flash('File not found')
        return redirect(url_for('index'))

    try:
        result = process_dental_record(filepath)

        return Response(
            result,
            mimetype='text/markdown',
            headers={"Content-disposition": f"attachment; filename=soap_analysis_{filename}.md"}
        )
    except Exception as e:
        flash(f'Error processing file: {str(e)}')
        return redirect(url_for('index'))


@app.route('/about')
def about():
    return render_template('about.html')


@app.context_processor
def utility_processor():
    def get_recent_files():
        return recent_files()

    return {'get_recent_files': get_recent_files}


if __name__ == '__main__':
    app.run(debug=True)