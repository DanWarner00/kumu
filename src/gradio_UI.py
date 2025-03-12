import gradio as gr
import tempfile
import os
import sys
import re

# Import your existing code
from kumu_framework1 import process_dental_record


def extract_soap_sections(final_summary):
    """Extract each SOAP section from the final summary with formatting preserved"""
    # Use regex to extract sections while preserving formatting
    subj_match = re.search(r'## SUBJECTIVE\s+(.*?)(?=##|\Z)', final_summary, re.DOTALL)
    obj_match = re.search(r'## OBJECTIVE\s+(.*?)(?=##|\Z)', final_summary, re.DOTALL)
    assess_match = re.search(r'## ASSESSMENT\s+(.*?)(?=##|\Z)', final_summary, re.DOTALL)
    plan_match = re.search(r'## PLAN\s+(.*?)(?=##|\Z)', final_summary, re.DOTALL)
    convo_match = re.search(r'## PERSONAL CONVERSATION\s+(.*?)(?=##|\Z)', final_summary, re.DOTALL)

    # Extract content or provide default message
    subjective = subj_match.group(1).strip() if subj_match else "No subjective information available"
    objective = obj_match.group(1).strip() if obj_match else "No objective information available"
    assessment = assess_match.group(1).strip() if assess_match else "No assessment information available"
    plan = plan_match.group(1).strip() if plan_match else "No plan information available"
    conversation = convo_match.group(1).strip() if convo_match else "No personal conversation identified"

    return subjective, objective, assessment, plan, conversation


def analyze_dental_record(file_content):
    """
    Process the uploaded file with the existing SOAP analysis code
    and extract formatted sections from the final summary

    Args:
        file_content: File content as bytes from Gradio

    Returns:
        Tuple of (subjective, objective, assessment, plan, conversation, full_summary) components
    """
    # Create a temporary file to store the uploaded content
    with tempfile.NamedTemporaryFile(suffix=".txt", delete=False) as temp_file:
        temp_path = temp_file.name
        # Write the uploaded file content to the temp file
        temp_file.write(file_content)

    try:
        # Process the file using the existing code to get the formatted SOAP summary
        full_summary = process_dental_record(temp_path)

        # Extract each component from the formatted summary
        subjective, objective, assessment, plan, conversation = extract_soap_sections(full_summary)

        return subjective, objective, assessment, plan, conversation, full_summary

    except Exception as e:
        error_msg = f"Error processing file: {str(e)}\n\nTraceback: {sys.exc_info()[2]}"
        return error_msg, error_msg, error_msg, error_msg, error_msg, error_msg
    finally:
        # Clean up the temporary file
        if os.path.exists(temp_path):
            os.remove(temp_path)


# Create the Gradio interface with enhanced UI
def create_interface():
    with gr.Blocks(theme=gr.themes.Soft(), title="Dental SOAP Analysis") as demo:
        gr.Markdown(
            """
            # 🦷 Dental SOAP Analysis Tool

            Upload a dental record text file to generate a structured SOAP analysis.
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                file_input = gr.File(
                    label="Upload Dental Record (TXT)",
                    file_types=[".txt"],
                    type="binary"
                )
                submit_btn = gr.Button("Generate SOAP Analysis", variant="primary", size="lg")

                with gr.Accordion("About SOAP Analysis", open=False):
                    gr.Markdown(
                        """
                        SOAP notes are a method of documentation used by healthcare providers:

                        - **Subjective**: Patient-reported symptoms and history
                        - **Objective**: Clinical findings and measurements
                        - **Assessment**: Diagnoses and professional evaluation
                        - **Plan**: Treatment recommendations and follow-up
                        - **Personal Conversation**: Non-medical topics discussed during the visit

                        This tool uses AI to extract and organize these components from dental records.
                        """
                    )

        # Status indicator
        status = gr.Textbox(label="Status", value="Ready to analyze", interactive=False)

        # Output components in a tabbed interface
        with gr.Tabs():
            with gr.TabItem("SOAP Components"):
                with gr.Row():
                    with gr.Column():
                        # Using Markdown components for better formatting
                        gr.Markdown("### 📋 Subjective")
                        subjective_output = gr.Markdown(
                            value="Patient-reported symptoms and history will appear here..."
                        )

                        gr.Markdown("### 🔍 Objective")
                        objective_output = gr.Markdown(
                            value="Clinical findings and measurements will appear here..."
                        )
                    with gr.Column():
                        gr.Markdown("### 🧠 Assessment")
                        assessment_output = gr.Markdown(
                            value="Diagnoses and professional evaluation will appear here..."
                        )

                        gr.Markdown("### 📝 Plan")
                        plan_output = gr.Markdown(
                            value="Treatment recommendations and follow-up will appear here..."
                        )

            with gr.TabItem("Personal Conversation"):
                gr.Markdown("### 💬 Personal Conversation Topics")
                conversation_output = gr.Markdown(
                    value="Non-medical conversation topics discussed during the visit will appear here..."
                )

                # Add some explanation about the purpose
                gr.Markdown(
                    """
                    *This section captures personal topics discussed during the dental visit that are unrelated to dental care,
                    such as hobbies, places of residence, family connections, work history, and other social topics.*
                    """
                )

            with gr.TabItem("Full Summary"):
                full_summary_output = gr.Markdown(
                    value="The complete formatted SOAP note will appear here..."
                )

        # Set up the submission action
        submit_btn.click(
            fn=lambda: "Processing... Please wait...",
            inputs=None,
            outputs=status,
            queue=False
        ).then(
            fn=analyze_dental_record,
            inputs=file_input,
            outputs=[subjective_output, objective_output, assessment_output, plan_output, conversation_output,
                     full_summary_output]
        ).then(
            fn=lambda: "Analysis complete!",
            inputs=None,
            outputs=status,
            queue=False
        )

    return demo


# Run the Gradio app
if __name__ == "__main__":
    demo = create_interface()
    demo.launch(share=True)  # Set share=False if you don't want a public link