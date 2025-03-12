"""
Simple test script for the SOAP dental analysis framework.
This script imports the kumu_framework1 module and tests its functionality.
"""

import sys
import re
from src.kumu_framework1 import process_dental_record, build_soap_graph


def extract_sections(full_summary):
    """Extract and return each section from the final SOAP summary."""
    sections = {}

    # Define all section headers to extract
    section_names = ['SUBJECTIVE', 'OBJECTIVE', 'ASSESSMENT', 'PLAN', 'PERSONAL CONVERSATION']

    # Extract each section
    for i, name in enumerate(section_names):
        # Find the section content between the current header and the next one (or end of text)
        pattern = f"## {name}\\s+(.*?)(?=## |$)"
        match = re.search(pattern, full_summary, re.DOTALL)

        if match:
            sections[name.lower().replace(' ', '_')] = match.group(1).strip()
        else:
            sections[name.lower().replace(' ', '_')] = f"Section '{name}' not found"

    return sections


def test_soap_analysis(file_path):
    """
    Run the SOAP analysis on a file and display each section.

    Args:
        file_path: Path to the dental record text file
    """
    try:
        # Process the file using the full pipeline
        print(f"Processing file: {file_path}")
        full_summary = process_dental_record(file_path)

        # Extract each section from the summary
        print("Extracting individual sections...")
        sections = extract_sections(full_summary)

        # Print each section with character count
        print("\n===== SOAP ANALYSIS RESULTS =====\n")

        for name, content in sections.items():
            display_name = name.upper().replace('_', ' ')
            print(f"--- {display_name} ({len(content)} characters) ---")
            print(content)
            print("-" * 50 + "\n")

        # Print the full summary
        print("===== FULL SUMMARY =====\n")
        print(full_summary)

        return True

    except Exception as e:
        print(f"Error running SOAP analysis: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    # Get the file path from command-line argument or use a default
    if len(sys.argv) > 1:
        file_path = sys.argv[1]
    else:
        file_path = "../data/6659.txt"  # Default file if none provided
        print(f"No file specified, using default: {file_path}")

    # Run the test
    success = test_soap_analysis(file_path)

    if success:
        print("\nTest completed successfully!")
    else:
        print("\nTest completed with errors.")