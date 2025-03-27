import requests
import os
from dataclasses import dataclass
from typing import List, Optional, Dict
import json
import anthropic
import openai


@dataclass
class PatientParams:
    """Parameters for generating a dental conversation"""
    name: str
    age: int
    gender: str
    description_ability: int  # 1-10 scale of how well they can describe their symptoms
    last_visit_months_ago: int
    diagnosis: str  # The diagnosis that will determine the conversation
    conversation_length: str = "medium"  # "short", "medium", or "long"


# API providers
API_PROVIDERS = {
    "local": "Local (Ollama)",
    "openai": "OpenAI",
    "anthropic": "Anthropic (Claude)"
}

# Common dental diagnoses for reference
DENTAL_DIAGNOSES = [
    "Dental Caries (Cavity)",
    "Gingivitis",
    "Periodontitis",
    "Dentin Hypersensitivity",
    "Cracked Tooth Syndrome",
    "Temporomandibular Joint Disorder (TMJ/TMD)",
    "Exposed Dentin from Gum Recession",
    "Pericoronitis",
    "Fractured Dental Restoration",
    "Failed Endodontic Treatment",
    "Advanced Periodontal Disease",
    "Occlusal Wear/Collapsed Bite",
    "Acute Dental Abscess",
    "Tooth Erosion",
    "Bruxism (Teeth Grinding)",
    "Pulpitis",
    "Dental Trauma",
    "Apical Periodontitis",
    "Enamel Hypoplasia",
    "Fluorosis"
]

# Conversation length options with expanded definitions
CONVERSATION_LENGTHS = {
    "short": {
        "exchanges": "15-20",
        "time": "10-minute",
        "token_estimate": 1000,
        "details": "brief",
        "personal_conversation": "minimal",
        "examination_detail": "basic",
        "treatment_detail": "concise",
        "min_exchanges": 15
    },
    "medium": {
        "exchanges": "30-40",
        "time": "15-minute",
        "token_estimate": 2000,
        "details": "moderate",
        "personal_conversation": "balanced",
        "examination_detail": "standard",
        "treatment_detail": "thorough",
        "min_exchanges": 30
    },
    "long": {
        "exchanges": "60-80",
        "time": "30-minute",
        "token_estimate": 4000,
        "details": "extensive",
        "personal_conversation": "substantial",
        "examination_detail": "comprehensive",
        "treatment_detail": "detailed with multiple options",
        "min_exchanges": 60
    }
}


def build_prompt(patient: PatientParams) -> str:
    """Build the system prompt based on patient parameters"""

    # Create examples of description levels
    description_ability_examples = {
        "Low (1-3)": [
            "My tooth hurts",
            "I have pain here (points)",
            "It feels bad when I eat cold things",
            "My mouth is sore"
        ],
        "Medium (4-7)": [
            "I've been having sharp pain in my upper right molar when I drink cold beverages",
            "My gums bleed when I brush, especially in the back",
            "This crown feels loose and sometimes food gets stuck under it",
            "I notice my teeth are sensitive to both hot and cold lately"
        ],
        "High (8-10)": [
            "I'm experiencing severe temperature sensitivity on tooth #18, especially with cold stimuli. The pain is sharp but subsides quickly when the stimulus is removed",
            "I've noticed receding gums around my lower incisors with increasing sensitivity at the cervical areas where the roots are becoming exposed",
            "My left TMJ has been clicking when I open wide and occasionally locks momentarily. I've also been waking up with soreness in my masseter muscles",
            "The composite restoration on my maxillary lateral incisor fractured two days ago. No sensitivity, but I can feel a sharp edge with my tongue"
        ]
    }

    # Determine which level of examples to include
    if patient.description_ability <= 3:
        example_level = "Low (1-3)"
    elif patient.description_ability <= 7:
        example_level = "Medium (4-7)"
    else:
        example_level = "High (8-10)"

    description_examples = "\n".join([f"  - \"{ex}\"" for ex in description_ability_examples[example_level]])

    # Get conversation length parameters
    length_params = CONVERSATION_LENGTHS.get(patient.conversation_length, CONVERSATION_LENGTHS["medium"])

    # Define SOAP requirements
    soap_requirements = """
    - Subjective: patient's description of symptoms, onset and duration of symptoms, aggravating/relieving factors, pain characteristics (sharp/dull, constant/intermittent), impact on daily activities, patient's medical history, patient's dental history
    - Objective: visual examination findings, percussion test results, mobility assessment, radiographic findings, periodontal measurements, vitality testing results
    - Assessment: diagnosis/differential diagnoses, etiology/contributing factors, severity assessment, prognosis
    - Plan: treatment recommendations, referrals if needed, follow-up timeline, home care instructions, prescribed medications
    """

    # Build length-specific instructions with more specific counts and structure
    length_specific_instructions = ""
    personal_topics = ""
    examination_detail = ""

    if patient.conversation_length == "short":
        length_specific_instructions = f"""
        For this SHORT conversation, you MUST:
        - Create EXACTLY 15-20 total exchanges (each Doctor/Patient response counts as one exchange)
        - Keep the dialogue brief but complete
        - Limit personal conversation to 2-3 exchanges
        - Make the examination dialogue concise
        - Focus on the primary diagnosis and a single treatment approach
        - Keep responses relatively short (1-3 sentences per speaking turn)
        """
        personal_topics = """
        Include brief mentions of 1-2 personal topics:
        - One hobby or interest
        - Basic family information
        """
        examination_detail = """
        Include a basic examination with:
        - Visual inspection of the affected area
        - Basic testing (tapping on tooth, etc.)
        - Brief findings description
        """
    elif patient.conversation_length == "medium":
        length_specific_instructions = f"""
        For this MEDIUM-LENGTH conversation, you MUST:
        - Create EXACTLY 30-40 total exchanges (each Doctor/Patient response counts as one exchange)
        - Include moderate detail throughout the dialogue
        - Include 5-7 exchanges of personal conversation
        - Provide a thorough examination with specific findings
        - Discuss the diagnosis and 2-3 treatment options
        - Include follow-up recommendations
        - Responses should be moderately detailed (2-4 sentences per speaking turn)
        """
        personal_topics = """
        Include moderate discussion of 2-3 personal topics:
        - Work/profession with some specific details
        - Family life with names and relationships
        - One hobby or recreational activity with specifics
        - Brief discussion of a current life event or stressor
        """
        examination_detail = """
        Include a thorough examination with:
        - Visual inspection of multiple areas
        - Multiple testing procedures (percussion, thermal testing)
        - Detailed observations of the affected area
        - Discussion of gum health and surrounding teeth
        """
    else:  # long
        length_specific_instructions = f"""
        For this LONG conversation, you MUST:
        - Create EXACTLY 60-80 total exchanges (each Doctor/Patient response counts as one exchange)
        - Create an extensive, detailed dialogue with rich descriptions
        - Include substantial personal conversation (at least 12-15 exchanges)
        - Go into specific details about the patient's life, work, family, hobbies, etc.
        - Include a comprehensive examination with detailed observations
        - Discuss multiple diagnostic possibilities before settling on the final diagnosis
        - Explore 3-4 treatment options with pros/cons of each
        - Include detailed preventive advice and home care instructions
        - Discuss long-term implications and follow-up plan in detail
        - Responses should be detailed (3-6 sentences per speaking turn in many cases)
        """
        personal_topics = """
        Include extensive discussion of 4-6 personal topics:
        - Work/profession with detailed discussion of responsibilities and challenges
        - Family life with multiple family members, their ages, activities, and relationships
        - Multiple hobbies or recreational activities with details about how long they've been doing them
        - Recent vacations or travel plans
        - Home life and living situation
        - Current stressors and life events with emotional responses
        - Future plans or goals
        """
        examination_detail = """
        Include a comprehensive examination with:
        - Detailed visual inspection of the entire oral cavity
        - Comprehensive testing (percussion, thermal, probing depths)
        - Radiographic findings discussion
        - Comparison with previous visits
        - Assessment of occlusion and bite relationship
        - Multiple observations about the affected area and surrounding structures
        - Discussion of oral hygiene status
        """

    # Structure generation guide based on length
    conversation_sections = ""
    if patient.conversation_length == "short":
        conversation_sections = """
        1. Brief greeting and minimal personal chat (1-2 exchanges)
        2. Quick transition to chief complaint
        3. Brief symptom assessment (2-3 exchanges)
        4. Concise examination (3-4 exchanges)
        5. Straightforward diagnosis explanation
        6. One main treatment recommendation
        7. Brief closing with simple follow-up plan
        """
    elif patient.conversation_length == "medium":
        conversation_sections = """
        1. Friendly greeting and personal conversation (3-4 exchanges)
        2. Transition to chief complaint
        3. Thorough symptom assessment (4-6 exchanges)
        4. Detailed examination with some personal chat mixed in (6-8 exchanges)
        5. Clear diagnosis explanation with causes
        6. Discussion of 2-3 treatment options (4-5 exchanges)
        7. Home care recommendations
        8. Some additional personal conversation (2-3 exchanges)
        9. Comprehensive closing with follow-up plan
        """
    else:  # long
        conversation_sections = """
        1. Extended greeting and substantial personal conversation (8-10 exchanges)
        2. Gradual transition to dental concerns
        3. Comprehensive symptom history and assessment (8-10 exchanges)
        4. In-depth examination with technical details (10-12 exchanges)
        5. More personal conversation during the examination (4-5 exchanges)
        6. Discussion of possible diagnoses (3-4 exchanges)
        7. Thorough explanation of final diagnosis with detailed causes (4-5 exchanges)
        8. Exploration of multiple treatment approaches with pros/cons (8-10 exchanges)
        9. Detailed home care and preventive recommendations (4-5 exchanges)
        10. More personal conversation (4-5 exchanges)
        11. Extended closing with comprehensive follow-up plan (3-4 exchanges)
        """

    # Build the prompt
    prompt = f"""
    You are a dental AI that generates realistic conversations between a dentist and a patient during a dental checkup. The conversation should feel natural and read like a transcript of a real conversation.

    # CRITICAL LENGTH REQUIREMENT:
    YOU MUST GENERATE EXACTLY {length_params["exchanges"]} EXCHANGES FOR THIS {patient.conversation_length.upper()} CONVERSATION.
    One exchange = one Doctor line plus one Patient line.
    This is the most important instruction - do not make the conversation too short!

    # FORMATTING RULES:
    - The output must ONLY contain the speakers and their exact words in this format:
      Doctor: What the doctor says
      Patient: What the patient says
    - DO NOT include ANY narrative descriptions, actions, or thoughts in parentheses
    - DO NOT include ANY stage directions like "(leaves office)" or "(points to tooth)"
    - DO NOT include ANY labels like "Subjective," "Assessment," or "Personal conversation"
    - The output should strictly alternate between Doctor and Patient speaking

    # Content Guidelines:
    - The conversation should simulate a typical {length_params["time"]} dental checkup
    - The patient should bring up an appropriate chief complaint based on the diagnosis
    - MUST include significant personal conversation about the patient's life, family, work, hobbies, current events, etc.
    - Personal conversation should be woven throughout the dialogue naturally
    - Words ONLY - no descriptions of actions, gestures, or movements

    # Patient Information:
    - Name: {patient.name}
    - Age: {patient.age}
    - Gender: {patient.gender}
    - Description ability: {patient.description_ability}/10
    - Last dental visit: {patient.last_visit_months_ago} months ago

    # REQUIRED DIAGNOSIS:
    - The dentist MUST diagnose the patient with: {patient.diagnosis}
    - CREATE a chief complaint that is appropriate for this diagnosis (the patient should mention this early in conversation)
    - Ensure the examination findings and discussions logically lead to this diagnosis
    - The symptoms described by the patient should be consistent with this diagnosis
    - The treatment recommendations should be appropriate for this specific diagnosis

    # Description Ability Explanation:
    The patient's description ability ({patient.description_ability}/10) indicates how specifically and accurately they can describe their dental issues:
    - 1-3: Very basic, vague descriptions with limited dental vocabulary and awareness
    - 4-7: Moderate ability to describe symptoms with some specific details
    - 8-10: Highly articulate with detailed descriptions, possibly using proper dental terminology

    Examples of descriptions at level {example_level}:
    {description_examples}

    # CONVERSATION LENGTH: {patient.conversation_length.upper()}
    {length_specific_instructions}

    # PERSONAL CONVERSATION TOPICS:
    {personal_topics}

    # EXAMINATION DETAIL:
    {examination_detail}

    # CONVERSATION STRUCTURE AND FLOW:
    {conversation_sections}

    # SOAP Elements to Include (but don't label them in the dialogue):
    {soap_requirements}

    Remember:
    - Include personal conversation throughout as specified
    - NEVER use parentheses for any reason
    - Output ONLY the speakers and their exact words
    - YOU MUST GENERATE EXACTLY {length_params["exchanges"]} EXCHANGES (this is critical!)
    - The final diagnosis MUST be {patient.diagnosis}
    - Do not end the conversation until you have reached at least {length_params["min_exchanges"]} exchanges
    """

    return prompt


def generate_with_local(prompt: str, model_name: str) -> str:
    """Generate conversation using local Ollama model"""
    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            json={
                "model": model_name,
                "prompt": prompt,
                "stream": False,
                "temperature": 0.7,
                "num_predict": 8000  # Increased to handle longer generations
            },
            timeout=600  # 10 minute timeout for longer conversations
        )
        response.raise_for_status()

        # Get the generated text
        result = response.json()
        return result.get("response", "Error: No response in result")

    except requests.exceptions.RequestException as e:
        return f"Error communicating with Ollama: {e}"


def generate_with_openai(prompt: str, model_name: str, api_key: str) -> str:
    """Generate conversation using OpenAI API"""
    try:
        client = openai.Client(api_key=api_key)
        response = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": "Generate the dental conversation."}
            ],
            temperature=0.7,
            max_tokens=8000  # Increased for longer conversations
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"Error using OpenAI API: {e}"


def generate_with_anthropic(prompt: str, model_name: str, api_key: str) -> str:
    """Generate conversation using Anthropic Claude API"""
    try:
        client = anthropic.Anthropic(api_key=api_key)
        response = client.messages.create(
            model=model_name,
            max_tokens=8000,  # Increased for longer conversations
            temperature=0.7,
            system=prompt,
            messages=[
                {"role": "user", "content": "Generate the dental conversation."}
            ]
        )
        return response.content[0].text
    except Exception as e:
        return f"Error using Anthropic API: {e}"


def post_process_conversation(conversation: str, min_exchanges: int) -> str:
    """
    Ensure the conversation meets minimum length requirements by checking
    the number of exchanges and adding additional dialogue if needed.

    Args:
        conversation: The generated conversation
        min_exchanges: Minimum number of exchanges required

    Returns:
        Processed conversation meeting length requirements
    """
    lines = conversation.strip().split("\n")
    # Filter out empty lines
    lines = [line for line in lines if line.strip()]

    # Count actual exchanges (a Doctor line followed by a Patient line)
    exchanges = 0
    for i in range(0, len(lines) - 1, 2):
        if i + 1 < len(lines) and lines[i].startswith("Doctor:") and lines[i + 1].startswith("Patient:"):
            exchanges += 1

    if exchanges >= min_exchanges:
        return conversation

    # If the conversation is too short, we could potentially add a note
    # but that would likely require regenerating the conversation
    return f"{conversation}\n\n[Note: This conversation has {exchanges} exchanges, which is fewer than the requested {min_exchanges} exchanges. Consider regenerating with a more capable model or increasing the token limit.]"


def generate_dental_conversation(patient: PatientParams, model_config: Dict) -> str:
    """
    Generate a dental conversation based on patient parameters and model configuration

    Args:
        patient: PatientParams object with patient details
        model_config: Dictionary with provider, model_name, and api_key

    Returns:
        Generated conversation text
    """
    # Build the prompt
    prompt = build_prompt(patient)

    # Get minimum exchanges required for this length
    min_exchanges = CONVERSATION_LENGTHS.get(patient.conversation_length, CONVERSATION_LENGTHS["medium"])[
        "min_exchanges"]

    # Generate based on provider
    provider = model_config.get("provider", "local")
    model_name = model_config.get("model_name", "mistral:latest")
    api_key = model_config.get("api_key", "")

    conversation = ""
    if provider == "local":
        conversation = generate_with_local(prompt, model_name)
    elif provider == "openai":
        conversation = generate_with_openai(prompt, model_name, api_key)
    elif provider == "anthropic":
        conversation = generate_with_anthropic(prompt, model_name, api_key)
    else:
        return f"Error: Unknown provider {provider}"

    # Post-process to ensure minimum length
    return post_process_conversation(conversation, min_exchanges)


# Main execution - MODIFY PARAMETERS HERE
if __name__ == "__main__":
    # SET YOUR PARAMETERS HERE - Change these values as needed
    patient = PatientParams(
        name="Sarah Johnson",  # Patient name
        age=45,  # Patient age
        gender="female",  # Patient gender
        description_ability=7,  # Description ability (1-10)
        last_visit_months_ago=6,  # Months since last visit
        diagnosis="Dentin Hypersensitivity",  # Specify the diagnosis
        conversation_length="medium"  # "short", "medium", or "long"
    )

    # Set model configuration
    model_config = {
        "provider": "local",  # "local", "openai", or "anthropic"
        "model_name": "mistral:latest",  # Model name
        "api_key": ""  # API key (not needed for local)
    }

    # Specify output file (or None to print to console)
    output_file = "conversation_output.txt"  # Set to None to print to console

    # Print information about what we're generating
    print(f"Generating dental conversation using {model_config['provider']} model: {model_config['model_name']}")
    print(f"Patient: {patient.name}, {patient.age}, {patient.gender}")
    print(f"Description ability: {patient.description_ability}/10")
    print(f"Last visit: {patient.last_visit_months_ago} months ago")
    print(f"Diagnosis: {patient.diagnosis}")
    print(f"Conversation length: {patient.conversation_length}")
    print("Generating conversation...")

    # Generate the conversation
    conversation = generate_dental_conversation(patient, model_config)

    # Output the conversation
    if output_file:
        with open(output_file, "w") as f:
            f.write(conversation)
        print(f"Conversation saved to {output_file}")
    else:
        print("\n===== GENERATED CONVERSATION =====\n")
        print(conversation)