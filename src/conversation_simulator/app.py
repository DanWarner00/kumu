from flask import Flask, render_template, request, redirect, url_for, flash, session
import os
from datetime import datetime
from conversation_generator import (
    PatientParams, generate_dental_conversation, DENTAL_DIAGNOSES,
    API_PROVIDERS, CONVERSATION_LENGTHS
)

app = Flask(__name__)
app.secret_key = "dental_conversation_generator"  # For flash messages
app.config["SESSION_TYPE"] = "filesystem"  # To store API keys

# Create a directory for saving conversations if it doesn't exist
SAVE_DIR = "generated_conversations"
os.makedirs(SAVE_DIR, exist_ok=True)

# Pre-defined Ollama models that might be available
LOCAL_MODELS = [
    "mistral:latest",
    "llama3:latest",
    "codellama:latest",
    "llama2:latest",
    "phi3:latest",
    "neural-chat:latest",
    "vicuna:latest",
    "gemma:latest",
    "orca-mini:latest"
]

# OpenAI models
OPENAI_MODELS = [
    "gpt-4o",
    "gpt-4-turbo",
    "gpt-4",
    "gpt-3.5-turbo",
]

# Anthropic models
ANTHROPIC_MODELS = [
    "claude-3-opus-20240229",
    "claude-3-sonnet-20240229",
    "claude-3-haiku-20240307",
]


@app.route("/", methods=["GET", "POST"])
def index():
    if request.method == "POST":
        # Get form data for patient
        name = request.form.get("name")
        age = int(request.form.get("age"))
        gender = request.form.get("gender")
        description_ability = int(request.form.get("description_ability"))
        last_visit_months_ago = int(request.form.get("last_visit_months_ago"))
        diagnosis = request.form.get("diagnosis")
        conversation_length = request.form.get("conversation_length", "medium")

        # Get model configuration
        provider = request.form.get("provider")
        model_name = request.form.get("model_name")
        api_key = request.form.get("api_key", "")

        # Save API key to session if provided
        if api_key and provider in ["openai", "anthropic"]:
            session[f"{provider}_api_key"] = api_key

        # Create patient parameters
        patient = PatientParams(
            name=name,
            age=age,
            gender=gender,
            description_ability=description_ability,
            last_visit_months_ago=last_visit_months_ago,
            diagnosis=diagnosis,
            conversation_length=conversation_length
        )

        # Set up model configuration
        model_config = {
            "provider": provider,
            "model_name": model_name,
            "api_key": api_key
        }

        try:
            # Generate conversation
            conversation = generate_dental_conversation(patient, model_config)

            # Save conversation to file
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{patient.name.replace(' ', '_')}_{timestamp}.txt"
            filepath = os.path.join(SAVE_DIR, filename)

            with open(filepath, "w") as f:
                # Add header with metadata
                f.write(f"# Dental Conversation\n")
                f.write(f"# Patient: {patient.name}, {patient.age}, {patient.gender}\n")
                f.write(f"# Description Ability: {patient.description_ability}/10\n")
                f.write(f"# Last Visit: {patient.last_visit_months_ago} months ago\n")
                f.write(f"# Diagnosis: {patient.diagnosis}\n")
                f.write(f"# Conversation Length: {patient.conversation_length}\n")
                f.write(f"# Generated with: {provider} model {model_name}\n")
                f.write(f"# Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

                # Write the conversation
                f.write(conversation)

            # Return the result template
            return render_template(
                "result.html",
                conversation=conversation,
                patient=patient,
                filename=filename,
                model_info=f"{provider.capitalize()} - {model_name}"
            )

        except Exception as e:
            flash(f"Error generating conversation: {str(e)}", "danger")
            return redirect(url_for("index"))

    # Get API keys from session if available
    openai_api_key = session.get("openai_api_key", "")
    anthropic_api_key = session.get("anthropic_api_key", "")

    # GET request - return the index template
    return render_template(
        "index.html",
        diagnoses=DENTAL_DIAGNOSES,
        providers=API_PROVIDERS,
        local_models=LOCAL_MODELS,
        openai_models=OPENAI_MODELS,
        anthropic_models=ANTHROPIC_MODELS,
        conversation_lengths=CONVERSATION_LENGTHS,
        openai_api_key=openai_api_key,
        anthropic_api_key=anthropic_api_key
    )


@app.route("/conversations")
def list_conversations():
    """List all generated conversations"""
    conversations = []
    for filename in os.listdir(SAVE_DIR):
        if filename.endswith(".txt"):
            filepath = os.path.join(SAVE_DIR, filename)
            creation_time = os.path.getctime(filepath)
            created = datetime.fromtimestamp(creation_time).strftime("%Y-%m-%d %H:%M:%S")

            # Extract patient name from filename
            patient_name = filename.split("_")[0].replace("_", " ")

            # Try to extract diagnosis and model from file
            diagnosis = "Unknown"
            model_info = "Unknown"
            length = "Unknown"
            try:
                with open(filepath, "r") as f:
                    for line in f:
                        if "# Diagnosis:" in line:
                            diagnosis = line.replace("# Diagnosis:", "").strip()
                        elif "# Generated with:" in line:
                            model_info = line.replace("# Generated with:", "").strip()
                        elif "# Conversation Length:" in line:
                            length = line.replace("# Conversation Length:", "").strip()
            except:
                pass

            conversations.append({
                "filename": filename,
                "created": created,
                "patient_name": patient_name,
                "diagnosis": diagnosis,
                "model": model_info,
                "length": length
            })

    # Sort by creation time (newest first)
    conversations.sort(key=lambda x: x["created"], reverse=True)

    return render_template("conversations.html", conversations=conversations)


@app.route("/view/<filename>")
def view_conversation(filename):
    """View a specific conversation"""
    filepath = os.path.join(SAVE_DIR, filename)
    if not os.path.exists(filepath):
        flash("Conversation file not found", "danger")
        return redirect(url_for("list_conversations"))

    with open(filepath, "r") as f:
        content = f.read()

    return render_template("view.html", filename=filename, content=content)


@app.route("/models/<provider>")
def get_models(provider):
    """Return models for a specific provider"""
    if provider == "local":
        return {"models": LOCAL_MODELS}
    elif provider == "openai":
        return {"models": OPENAI_MODELS}
    elif provider == "anthropic":
        return {"models": ANTHROPIC_MODELS}
    else:
        return {"models": []}


if __name__ == "__main__":
    app.run(debug=True)