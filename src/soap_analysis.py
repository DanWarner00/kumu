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
def get_local_mistral(temperature=0.4):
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
    """Process the subjective component of the dental record."""
    llm = get_local_mistral(temperature=0.4)  # Very low temperature to reduce hallucinations

    prompt = f"""
    You are a dental specialist focused on extracting patient SUBJECTIVE information.

    SUBJECTIVE information includes:
    - Chief complaint from the patient (in their own words)
    - History of present illness (HPI)
    - Medical history, surgical history, family history, social history
    - Review of symptoms as described by the patient
    - Current medications and allergies
    - Patient's description of pain, discomfort, or concerns
    - Patient-reported oral hygiene habits

    IMPORTANT INSTRUCTIONS:
    1. ONLY extract information that is EXPLICITLY stated in the text.
    2. DO NOT make up or infer any information not directly stated, including:
       - Do not infer patient age if not stated
       - Do not infer vital signs if not stated
       - Do not infer allergies or medications if not mentioned
       - Do not assign specific tooth numbers unless explicitly mentioned
    3. If certain information is not present, simply state "Not mentioned in the transcript" for that category.
    4. Use direct quotes from the patient when possible.
    5. Stick strictly to what is stated in the text.

    Review the following dental record text and extract ONLY the SUBJECTIVE information.
    DO NOT include information from clinical examination, measurements, or professional observations.

    Text: {state['input_text']}

    Format your response as JSON with:
    - summary: A concise summary of subjective information
    - key_points: A list of key subjective points
    """

    parser = JsonOutputParser(pydantic_object=SubjectiveOutput)
    response = llm.invoke(prompt)
    try:
        output = parser.invoke(response)
        subjective_summary = output["summary"]
    except Exception as e:
        subjective_summary = response  # Fallback to raw response if parsing fails

    return {"subjective": subjective_summary}


def analyze_objective(state: SOAPState) -> Dict:
    """Process the objective component of the dental record."""
    llm = get_local_mistral(temperature=0.4)  # Very low temperature to reduce hallucinations

    prompt = f"""
    You are a dental specialist focused on extracting OBJECTIVE clinical findings.

    OBJECTIVE information includes:
    - Vital signs (blood pressure, pulse, etc.) if mentioned
    - Clinical examination findings:
      * Intraoral examination (teeth, gums, soft tissues, occlusion)
      * Extraoral examination (TMJ, lymph nodes, facial symmetry)
    - Laboratory test results if mentioned
    - Imaging results (PA, panoramic, CT scans)
    - Measurements and observations made by the dental professional
    - Charting data and periodontal measurements if mentioned
    - Diagnostic test results (pulp vitality, percussion, palpation)

    IMPORTANT INSTRUCTIONS:
    1. ONLY extract information that is EXPLICITLY stated in the text.
    2. DO NOT make up or infer any information not directly stated, including:
       - Do not infer vital signs if not stated
       - Do not infer specific tooth numbers unless explicitly mentioned
       - Do not infer diagnostic test results unless explicitly mentioned
    3. If certain information is not present, simply state "Not mentioned in the transcript" for that category.
    4. Use direct quotes from the professional when possible.
    5. Stick strictly to what is stated in the text.

    Review the following dental record text and extract ONLY the OBJECTIVE information.
    DO NOT include patient-reported symptoms or treatment plans.

    Text: {state['input_text']}

    Format your response as JSON with:
    - summary: A concise summary of objective findings
    - findings: A list of key objective clinical findings
    """

    parser = JsonOutputParser(pydantic_object=ObjectiveOutput)
    response = llm.invoke(prompt)
    try:
        output = parser.invoke(response)
        objective_summary = output["summary"]
    except Exception as e:
        objective_summary = response  # Fallback to raw response if parsing fails

    return {"objective": objective_summary}


def analyze_assessment(state: SOAPState) -> Dict:
    """Process the assessment component of the dental record."""
    llm = get_local_mistral(temperature=0.4)  # Very low temperature to reduce hallucinations

    prompt = f"""
    You are a dental specialist focused on dental ASSESSMENTS and diagnoses.

    ASSESSMENT information includes:
    - Primary diagnosis of the patient's condition(s)
    - Differential diagnoses considered
    - Specific tooth or area diagnosis (e.g., "Distal occlusal caries on #30")
    - Dental hygiene diagnosis
    - Prognosis for the identified conditions
    - Severity assessment of the dental condition
    - Risk factors affecting the diagnosis

    IMPORTANT INSTRUCTIONS:
    1. ONLY extract information that is EXPLICITLY stated in the text.
    2. DO NOT make up or infer any information not directly stated, including:
       - Do not infer specific conditions unless explicitly diagnosed
       - Do not infer specific tooth numbers unless explicitly mentioned
       - Do not infer severity levels unless explicitly stated
    3. If certain information is not present, simply state "Not mentioned in the transcript" for that category.
    4. Use direct quotes from the dental professional when possible.
    5. Stick strictly to what is stated in the text.
    6. Do not create diagnostic terminology that isn't explicitly used in the text.

    Review the following dental record text and extract ONLY the ASSESSMENT information.
    Base your assessment on both the subjective and objective information previously identified.

    Subjective Information: {state['subjective']}
    Objective Information: {state['objective']}
    Full Text: {state['input_text']}

    Format your response as JSON with:
    - summary: A concise summary of the assessment
    - diagnoses: A list of diagnoses or suspected conditions
    - reasoning: Brief explanation of diagnostic reasoning
    """

    parser = JsonOutputParser(pydantic_object=AssessmentOutput)
    response = llm.invoke(prompt)
    try:
        output = parser.invoke(response)
        assessment_summary = output["summary"]
    except Exception as e:
        assessment_summary = response  # Fallback to raw response if parsing fails

    return {"assessment": assessment_summary}


def analyze_plan(state: SOAPState) -> Dict:
    """Process the plan component of the dental record."""
    llm = get_local_mistral(temperature=0.4)  # Very low temperature to reduce hallucinations

    prompt = f"""
    You are a dental specialist focused on treatment PLANNING.

    PLAN information includes:
    - Procedures performed during the current visit
    - Planned procedures for future visits
    - Medications prescribed or administered
    - Patient education provided
    - Oral hygiene instructions given
    - Referrals to specialists if needed
    - Follow-up appointments scheduled
    - Home care recommendations
    - Treatment alternatives discussed with patient
    - Consent information
    - Treatment sequence and priority

    IMPORTANT INSTRUCTIONS:
    1. ONLY extract information that is EXPLICITLY stated in the text.
    2. DO NOT make up or infer any information not directly stated, including:
       - Do not infer specific procedures unless explicitly mentioned
       - Do not infer medication dosages unless explicitly stated
       - Do not infer follow-up timelines unless explicitly mentioned
       - Do not infer specific tooth numbers for treatment unless explicitly mentioned
    3. If certain information is not present, simply state "Not mentioned in the transcript" for that category.
    4. Use direct quotes from the dental professional when possible.
    5. Stick strictly to what is stated in the text.

    Review the following dental record text and extract ONLY the PLAN information.
    The plan should logically follow from the assessment and address the diagnosed conditions.

    Subjective Information: {state['subjective']}
    Objective Information: {state['objective']}
    Assessment: {state['assessment']}
    Full Text: {state['input_text']}

    Format your response as JSON with:
    - summary: A concise summary of the treatment plan
    - treatment_steps: A list of recommended treatments in order
    - follow_up: Recommendations for follow-up care
    """

    parser = JsonOutputParser(pydantic_object=PlanOutput)
    response = llm.invoke(prompt)
    try:
        output = parser.invoke(response)
        plan_summary = output["summary"]
    except Exception as e:
        plan_summary = response  # Fallback to raw response if parsing fails

    return {"plan": plan_summary}


def analyze_conversation(state: SOAPState) -> Dict:
    """Extract personal conversation topics unrelated to dental care."""
    llm = get_local_mistral(temperature=0.1)  # Very low temperature for factual extraction

    prompt = f"""
    You are an expert at identifying SPECIFIC personal details shared during a dental appointment.

    FOCUS EXCLUSIVELY on extracting SPECIFIC personal facts about the patient's life, work, hobbies, family, etc.

    DO NOT mention anything about:
    - Teeth, dental health, or oral hygiene
    - Medical conditions or symptoms
    - Treatment plans or procedures
    - Dental appointments or scheduling
    - Payments or insurance

    Examples of what TO extract (be this specific):
    - "Patient plays basketball twice weekly and has a tournament in June"
    - "Patient works as a junior software developer at CyberSystems downtown"
    - "Patient has recently retired"
    - "Patient used to live in this state but has just moved"
    - "Patient recently moved to the area three months ago"
    - "Patient played basketball at Michigan State University"
    - "Patient has been teaching themselves guitar for the past year"
    - "Patient enjoys hiking outside the city"

    INSTRUCTIONS:
    1. Extract ONLY non-dental personal facts and details
    2. Be SPECIFIC - include names, places, timeframes mentioned
    3. Format as a bulleted list of distinct facts
    4. Each bullet should contain ONE specific detail
    5. Use the patient's exact wording when possible

    Input transcript: {state['input_text']}

    FORMAT YOUR RESPONSE EXACTLY LIKE THIS:

    # Personal Details

    * [Specific personal fact about work]
    * [Specific personal fact about hobbies]
    * [Specific personal fact about family]
    * [Additional specific details shared]

    DO NOT include ANY dental-related information whatsoever.
    """

    # Get raw extraction of personal details
    extraction_output = llm.invoke(prompt)

    # Apply a strict filter to ensure no dental content remains
    dental_terms = [
        "tooth", "teeth", "dental", "dentist", "filling", "crown", "cavity",
        "brush", "floss", "gum", "molar", "root canal", "x-ray", "cleaning",
        "appointment", "insurance", "treatment", "procedure", "tmj", "jaw pain",
        "grinding", "night guard", "sensitivity", "decay", "plaque", "tartar",
        "hygienist", "periodontal", "wisdom teeth"
    ]

    # Filter out any lines containing dental terms
    filtered_lines = []
    for line in extraction_output.split("\n"):
        if not any(term in line.lower() for term in dental_terms):
            filtered_lines.append(line)

    filtered_output = "\n".join(filtered_lines)

    # If we lost too much content, try again with a more explicit approach
    if len(filtered_output.strip()) < 100 or "* " not in filtered_output:
        retry_prompt = f"""
        Extract ONLY the following specific personal information from this dental visit transcript:

        1. Patient's job/career details
        2. Patient's hobbies and interests
        3. Patient's education background
        4. Patient's living situation/recent moves
        5. Any other personal life details shared

        Format as bullet points with SPECIFIC details. DO NOT mention ANYTHING about dental care, teeth, oral health, treatment, or medical conditions.

        Input transcript: {state['input_text']}
        """

        extraction_output = llm.invoke(retry_prompt)
        filtered_lines = []
        for line in extraction_output.split("\n"):
            if not any(term in line.lower() for term in dental_terms):
                filtered_lines.append(line)

        filtered_output = "\n".join(filtered_lines)

    # Ensure we have a proper header
    if "# Personal Details" not in filtered_output:
        filtered_output = "# Personal Details\n\n" + filtered_output

    # If we still have nothing useful, provide a clear message
    if len(filtered_output.strip()) < 50:
        filtered_output = "# Personal Details\n\n* No significant non-dental personal details were shared in this conversation."

    return {"conversation_summary": filtered_output}

def create_final_summary(state: SOAPState) -> Dict:
    """Create a comprehensive SOAP summary."""
    llm = get_local_mistral(temperature=0.4)  # Very low temperature to reduce hallucinations

    # Check if we have personal conversation content
    has_conversation = (
            state.get('conversation_summary') and
            len(state.get('conversation_summary', '').strip()) > 10 and
            "limited" not in state.get('conversation_summary', '').lower() and
            "no personal" not in state.get('conversation_summary', '').lower()
    )

    # If we don't have conversation content, don't mention it in the prompt
    if not has_conversation:
        prompt = f"""
        You are a dental specialist creating a comprehensive SOAP note summary.
        Based on the analyzed components, create a well-formatted SOAP summary following dental best practices.

        IMPORTANT INSTRUCTIONS:
        1. ONLY include information that was EXPLICITLY stated in the original text.
        2. DO NOT add any new information that wasn't in the source material.
        3. If a section has little or no information, simply state "Limited information available in the transcript" rather than making up content.
        4. Use direct quotes when possible.
        5. DO NOT invent specific details like:
           - Patient age if not stated
           - Vital signs if not mentioned
           - Specific tooth numbers unless explicitly stated
           - Specific diagnoses unless explicitly stated
           - Follow-up timelines unless explicitly mentioned

        Follow this structured format:

        # SOAP DENTAL ANALYSIS

        ## SUBJECTIVE
        [Include only explicitly stated subjective information from the patient]

        ## OBJECTIVE
        [Include only explicitly stated clinical findings and measurements]

        ## ASSESSMENT
        [Include only explicitly stated diagnoses and professional evaluation]

        ## PLAN
        [Include only explicitly stated treatment plan and recommendations]

        Use the following information to create this summary:

        Subjective: {state['subjective']}
        Objective: {state['objective']}
        Assessment: {state['assessment']}
        Plan: {state['plan']}

        Make sure each section contains only the appropriate information for that category, following standard dental SOAP documentation guidelines.
        """
    else:
        # Include the personal conversation section in the prompt
        prompt = f"""
        You are a dental specialist creating a comprehensive SOAP note summary.
        Based on the analyzed components, create a well-formatted SOAP summary following dental best practices.

        IMPORTANT INSTRUCTIONS:
        1. ONLY include information that was EXPLICITLY stated in the original text.
        2. DO NOT add any new information that wasn't in the source material.
        3. If a section has little or no information, simply state "Limited information available in the transcript" rather than making up content.
        4. Use direct quotes when possible.
        5. DO NOT invent specific details like:
           - Patient age if not stated
           - Vital signs if not mentioned
           - Specific tooth numbers unless explicitly stated
           - Specific diagnoses unless explicitly stated
           - Follow-up timelines unless explicitly mentioned
        6. IMPORTANT: Make sure to INCLUDE the PERSONAL CONVERSATION section in your final output.

        Follow this structured format:

        # SOAP DENTAL ANALYSIS

        ## SUBJECTIVE
        [Include only explicitly stated subjective information from the patient]

        ## OBJECTIVE
        [Include only explicitly stated clinical findings and measurements]

        ## ASSESSMENT
        [Include only explicitly stated diagnoses and professional evaluation]

        ## PLAN
        [Include only explicitly stated treatment plan and recommendations]

        ## PERSONAL CONVERSATION
        [Include the personal conversation summary as provided]

        Use the following information to create this summary:

        Subjective: {state['subjective']}
        Objective: {state['objective']}
        Assessment: {state['assessment']}
        Plan: {state['plan']}
        Personal Conversation: {state['conversation_summary']}

        Make sure each section contains only the appropriate information for that category, following standard dental SOAP documentation guidelines.
        THE PERSONAL CONVERSATION SECTION MUST BE INCLUDED IN YOUR RESPONSE.
        """

    # Get the response from the LLM
    response = llm.invoke(prompt)

    # Make sure the personal conversation section is included if we have content
    if has_conversation and "## PERSONAL CONVERSATION" not in response:
        # Append the section if it's missing
        response = response.strip() + f"\n\n## PERSONAL CONVERSATION\n{state['conversation_summary']}"

    return {"final_summary": response}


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