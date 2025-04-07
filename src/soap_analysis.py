from typing import Dict, List, TypedDict
from pydantic import BaseModel

from langchain_core.output_parsers import JsonOutputParser
from langchain_community.llms import Ollama

from langgraph.graph import StateGraph, END


# Define the state of our graph
class SOAPState(TypedDict):
    input_text: str
    subjective: str
    objective: str
    assessment: str
    plan: str
    conversation_summary: str  # For personal conversation
    final_summary: str


# Get the local Mistral model via Ollama
def get_local_mistral(temperature=0.2):
    return Ollama(model="mistral:latest", temperature=temperature)


# Output parsers
class SubjectiveOutput(BaseModel):
    summary: str
    key_points: List[str]


class ObjectiveOutput(BaseModel):
    summary: str
    findings: List[str]


class AssessmentOutput(BaseModel):
    summary: str
    diagnoses: List[str]
    reasoning: str


class PlanOutput(BaseModel):
    summary: str
    treatment_steps: List[str]
    follow_up: str


class ConversationOutput(BaseModel):
    summary: str
    topics: List[str]
    details: Dict[str, str]  # Added field for more detailed topic breakdown


# Node functions for each SOAP component
def analyze_subjective(state: SOAPState) -> Dict:
    """Process the subjective component of the dental record using a question-based approach."""
    llm = get_local_mistral(temperature=0.2)  # Very low temperature to reduce hallucinations

    prompt = f"""
    You are a dental specialist analyzing a patient-dentist conversation to extract SUBJECTIVE information.

    Follow this specific process:

    1. First, generate 5 essential questions that will help extract the patient's subjective experience:
       - What is the patient's chief complaint or main concern?
       - What symptoms is the patient experiencing and for how long?
       - What triggers or relieves these symptoms?
       - What is the patient's relevant dental and medical history?
       - What are the patient's oral hygiene habits and practices?

    2. Then, answer each of these questions in detail based ONLY on what the patient explicitly stated.
       - Use the patient's exact words when possible
       - Do NOT include the dentist's observations or opinions
       - If information is not provided for a question, state "Not mentioned by patient"

    3. Finally, create a concise "SUBJECTIVE" summary using your answers, formatted as bullet points.
       - Focus only on clinically relevant information
       - Organize by complaint, symptoms, duration, triggers, history, and habits
       - Keep each bullet brief and factual

    Input transcript: {state['input_text']}

    Format your final response as:

    ## SUBJECTIVE

    * Chief complaint: [Patient's main concern in their own words]
    * Symptoms: [Specific symptoms reported by patient]
    * Duration: [How long symptoms have been present]
    * Triggers/Relief: [What makes symptoms better or worse]
    * History: [Relevant dental/medical history mentioned]
    * Habits: [Patient's oral hygiene practices]
    """

    # Get response from LLM
    response = llm.invoke(prompt)

    # Extract text content based on the model type
    if hasattr(response, 'content'):  # Claude API response
        subjective_output = response.content
    else:  # Ollama response or string
        subjective_output = str(response)

    # Process the output to ensure it has the proper format
    if "## SUBJECTIVE" not in subjective_output:
        subjective_output = "## SUBJECTIVE\n\n" + subjective_output

    return {"subjective": subjective_output}


# OBJECTIVE ANALYSIS - Question-based approach
def analyze_objective(state: SOAPState) -> Dict:
    """Process the objective component of the dental record using a question-based approach."""
    llm = get_local_mistral(temperature=0.2)

    prompt = f"""
    You are a dental specialist analyzing a patient-dentist conversation to extract OBJECTIVE information.

    Follow this specific process:

    1. First, generate 5 essential questions that will help extract the dentist's objective findings:
       - What clinical observations did the dentist make during examination?
       - What specific teeth or oral structures show abnormalities?
       - What imaging findings (x-rays, etc.) were noted?
       - What measurements or test results were recorded?
       - What visual or tactile characteristics of the condition were described?

    2. Then, answer each of these questions in detail based ONLY on what the dentist explicitly observed.
       - Focus on clinical findings, not patient reports
       - Include specific tooth numbers when mentioned
       - If information is not provided for a question, state "Not documented"

    3. Finally, create a concise "OBJECTIVE" summary using your answers, formatted as bullet points.
       - Focus only on observable clinical data
       - Organize by examination findings, imaging results, and measurements
       - Keep each bullet brief and factual

    Input transcript: {state['input_text']}

    Format your final response as:

    ## OBJECTIVE

    * Examination: [Specific visual/tactile findings]
    * Specific teeth: [Conditions of individual teeth]
    * Imaging: [X-ray or other imaging findings]
    * Tests/measurements: [Results of any clinical tests]
    * Other findings: [Additional relevant observations]
    """

    objective_output = llm.invoke(prompt)

    # Ensure proper formatting
    if "## OBJECTIVE" not in objective_output:
        objective_output = "## OBJECTIVE\n\n" + objective_output

    return {"objective": objective_output}


# ASSESSMENT ANALYSIS - Question-based approach
def analyze_assessment(state: SOAPState) -> Dict:
    """Process the assessment component of the dental record using a question-based approach."""
    llm = get_local_mistral(temperature=0.2)

    prompt = f"""
    You are a dental specialist analyzing a patient-dentist conversation to extract ASSESSMENT information.

    Follow this specific process:

    1. First, generate 5 essential questions that will help extract the dentist's diagnostic assessment:
       - What specific dental conditions or diagnoses did the dentist identify?
       - What is the underlying cause of the patient's symptoms?
       - What is the severity or progression of the condition?
       - What risk factors or contributing factors were identified?
       - What is the prognosis or expected outcome of the condition?

    2. Then, answer each of these questions in detail based ONLY on what the dentist explicitly stated.
       - Focus on diagnoses and clinical judgments
       - Include specific tooth numbers or locations when mentioned
       - If information is not provided for a question, state "Not documented"

    3. Finally, create a concise "ASSESSMENT" summary using your answers, formatted as bullet points.
       - Focus only on diagnoses and clinical judgments
       - Use proper dental terminology
       - Keep each bullet brief and factual

    Input transcript: {state['input_text']}
    Subjective Information: {state['subjective']}
    Objective Information: {state['objective']}

    Format your final response as:

    ## ASSESSMENT

    * Primary diagnosis: [Main dental condition identified]
    * Secondary findings: [Additional conditions noted]
    * Etiology: [Identified cause of the condition]
    * Severity: [Stage or progression of condition]
    * Prognosis: [Expected outcome if treated/untreated]
    """

    assessment_output = llm.invoke(prompt)

    # Ensure proper formatting
    if "## ASSESSMENT" not in assessment_output:
        assessment_output = "## ASSESSMENT\n\n" + assessment_output

    return {"assessment": assessment_output}


# PLAN ANALYSIS - Question-based approach
def analyze_plan(state: SOAPState) -> Dict:
    """Process the plan component of the dental record using a question-based approach."""
    llm = get_local_mistral(temperature=0.2)

    prompt = f"""
    You are a dental specialist analyzing a patient-dentist conversation to extract PLAN information.

    Follow this specific process:

    1. First, generate 5 essential questions that will help extract the treatment plan:
       - What specific treatments or procedures did the dentist recommend?
       - What is the timeline or sequence for the proposed treatments?
       - What home care instructions were provided to the patient?
       - What follow-up appointments were scheduled or recommended?
       - What patient education or preventive measures were discussed?

    2. Then, answer each of these questions in detail based ONLY on what was explicitly stated.
       - Focus on specific treatment recommendations
       - Include timeframes when mentioned
       - If information is not provided for a question, state "Not documented"

    3. Finally, create a concise "PLAN" summary using your answers, formatted as bullet points.
       - List treatments in order of priority or sequence
       - Include home care instructions
       - Note follow-up recommendations
       - Keep each bullet brief and actionable

    Input transcript: {state['input_text']}
    Subjective Information: {state['subjective']}
    Objective Information: {state['objective']}
    Assessment: {state['assessment']}

    Format your final response as:

    ## PLAN

    * Immediate treatment: [Procedures performed or scheduled soon]
    * Future treatment: [Planned procedures for later]
    * Home care: [Instructions for patient self-care]
    * Follow-up: [Next appointment timing and purpose]
    * Prevention: [Recommendations to prevent future issues]
    """

    plan_output = llm.invoke(prompt)

    # Ensure proper formatting
    if "## PLAN" not in plan_output:
        plan_output = "## PLAN\n\n" + plan_output

    return {"plan": plan_output}


# PERSONAL CONVERSATION ANALYSIS - Question-based approach
def analyze_conversation(state: SOAPState) -> Dict:
    """Extract personal conversation topics using a question-based approach."""
    llm = get_local_mistral(temperature=0.1)

    prompt = f"""
    You are analyzing a dental appointment transcript to extract ONLY non-dental personal conversation.

    Follow this specific process:

    1. First, generate 5 essential questions to identify personal conversation topics:
       - What does the patient do for work or profession?
       - What hobbies or interests does the patient mention?
       - What personal life events or milestones were discussed?
       - What family information was shared during the conversation?
       - What other personal details (travel, education, etc.) were mentioned?

    2. Then, answer each of these questions based ONLY on non-dental personal conversation.
       - IGNORE all dental-related topics completely
       - Focus on specific personal details shared
       - If information is not provided for a question, state "Not mentioned"

    3. Finally, create a concise "PERSONAL CONVERSATION" summary using your answers, formatted as bullet points.
       - Include ONLY non-dental personal information
       - Be specific about details mentioned (names, places, timeframes)
       - Keep each bullet brief and factual

    Input transcript: {state['input_text']}

    Format your final response as:

    ## PERSONAL CONVERSATION

    * Work/Career: [Specific job details]
    * Hobbies/Interests: [Activities the patient enjoys]
    * Recent Events: [Recent life happenings]
    * Family: [Information about family members]
    * Other: [Additional personal details shared]
    """

    conversation_output = llm.invoke(prompt)

    # Apply strict filtering to remove any dental terms
    dental_terms = [
        "tooth", "teeth", "dental", "dentist", "filling", "crown", "cavity",
        "brush", "floss", "gum", "molar", "root canal", "x-ray", "cleaning",
        "appointment", "insurance", "treatment", "procedure", "tmj", "jaw pain",
        "grinding", "night guard", "sensitivity", "decay", "plaque", "tartar",
        "hygienist", "periodontal", "wisdom teeth"
    ]

    # Filter line by line
    filtered_lines = []
    for line in conversation_output.split("\n"):
        if not any(term in line.lower() for term in dental_terms):
            filtered_lines.append(line)

    filtered_output = "\n".join(filtered_lines)

    # Ensure proper formatting
    if "## PERSONAL CONVERSATION" not in filtered_output:
        filtered_output = "## PERSONAL CONVERSATION\n\n" + filtered_output

    # If we filtered too much content
    if len(filtered_output.strip()) < 50:
        filtered_output = "## PERSONAL CONVERSATION\n\n* No significant non-dental personal conversation was detected."

    return {"conversation_summary": filtered_output}


# FINAL SUMMARY - Direct combination with no additional processing
def create_final_summary(state: SOAPState) -> Dict:
    """Combine all sections directly without further LLM processing."""

    # Simply combine sections with proper formatting
    final_summary = "# DENTAL SOAP NOTE\n\n"

    # Add each section, ensuring proper formatting
    for section_key, header in [
        ('subjective', 'SUBJECTIVE'),
        ('objective', 'OBJECTIVE'),
        ('assessment', 'ASSESSMENT'),
        ('plan', 'PLAN')
    ]:
        section_content = state.get(section_key, "")

        # Remove existing header if present to avoid duplication
        if f"## {header}" in section_content:
            section_content = section_content.replace(f"## {header}", "")

        # Add properly formatted section
        final_summary += f"## {header}\n{section_content.strip()}\n\n"

    # Add personal conversation if available
    if state.get('conversation_summary'):
        conv_content = state['conversation_summary']
        if "## PERSONAL CONVERSATION" in conv_content:
            conv_content = conv_content.replace("## PERSONAL CONVERSATION", "")

        final_summary += f"## PERSONAL CONVERSATION\n{conv_content.strip()}"

    return {"final_summary": final_summary}


# Build the graph
def build_soap_graph():
    # Initialize our graph
    graph = StateGraph(SOAPState)

    # Add nodes for each SOAP component
    graph.add_node("analyze_subjective", analyze_subjective)
    graph.add_node("analyze_objective", analyze_objective)
    graph.add_node("analyze_assessment", analyze_assessment)
    graph.add_node("analyze_plan", analyze_plan)
    graph.add_node("analyze_conversation", analyze_conversation)
    graph.add_node("create_final_summary", create_final_summary)

    # Define the flow
    graph.add_edge("analyze_subjective", "analyze_objective")
    graph.add_edge("analyze_objective", "analyze_assessment")
    graph.add_edge("analyze_assessment", "analyze_plan")
    graph.add_edge("analyze_plan", "analyze_conversation")
    graph.add_edge("analyze_conversation", "create_final_summary")
    graph.add_edge("create_final_summary", END)

    # Set the entry point
    graph.set_entry_point("analyze_subjective")

    return graph.compile()


# Main function to process a text file
def process_dental_record(file_path: str) -> str:
    """
    Process a dental record text file and return a SOAP summary.

    Args:
        file_path: Path to the text file containing the dental record

    Returns:
        A formatted SOAP summary
    """
    # Read the input file
    with open(file_path, 'r') as file:
        input_text = file.read()

    # Create the graph
    soap_graph = build_soap_graph()

    # Run the graph
    result = soap_graph.invoke({"input_text": input_text})

    return result["final_summary"]


# Example usage
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Process dental records using SOAP analysis')
    parser.add_argument('file_path', type=str, help='Path to the dental record text file')
    parser.add_argument('--output', type=str, help='Path to save the output summary', default=None)

    args = parser.parse_args()

    # Process the file
    summary = process_dental_record(args.file_path)

    # Print or save the output
    if args.output:
        with open(args.output, 'w') as f:
            f.write(summary)
        print(f"SOAP analysis saved to {args.output}")
    else:
        print("\n=== SOAP DENTAL ANALYSIS ===\n")
        print(summary)