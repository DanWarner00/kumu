"""
Debug test script for SOAP analysis
Captures and displays intermediate results of the SOAP analysis process
"""

import time
from src. soap_analysis import build_soap_graph

# Configure your test file path here
TEST_FILE_PATH = "../data/6659.txt"  # Change this to your transcript file path

def print_section(title, content):
    """Print a formatted section with title and content"""
    separator = "=" * 80
    print(f"\n{separator}")
    print(f" {title} ".center(80, "="))
    print(f"{separator}\n")
    print(content)
    print("\n")

def run_debug_test():
    """Run the SOAP analysis on the test file with debugging"""
    print(f"Processing file: {TEST_FILE_PATH}")
    print("This may take a minute depending on the model speed...\n")

    try:
        # Read the input file
        with open(TEST_FILE_PATH, 'r') as file:
            input_text = file.read()
            print(f"Successfully read file: {len(input_text)} characters")

        # Create the graph
        print("Building SOAP graph...")
        soap_graph = build_soap_graph()
        print("SOAP graph built successfully")

        # Instead of running the full pipeline at once, let's process step by step
        print("\nRunning SOAP analysis steps separately:")

        # Initial state
        state = {"input_text": input_text}

        # Step 1: Subjective
        print("\nProcessing SUBJECTIVE component...")
        start_time = time.time()
        from src.soap_analysis import analyze_subjective
        subjective_result = analyze_subjective(state)
        print(f"SUBJECTIVE processing completed in {time.time() - start_time:.2f} seconds")
        state.update(subjective_result)
        print_section("SUBJECTIVE RESULT", state["subjective"])

        # Step 2: Objective
        print("\nProcessing OBJECTIVE component...")
        start_time = time.time()
        from src.soap_analysis import analyze_objective
        objective_result = analyze_objective(state)
        print(f"OBJECTIVE processing completed in {time.time() - start_time:.2f} seconds")
        state.update(objective_result)
        print_section("OBJECTIVE RESULT", state["objective"])

        # Step 3: Assessment
        print("\nProcessing ASSESSMENT component...")
        start_time = time.time()
        from src.soap_analysis import analyze_assessment
        assessment_result = analyze_assessment(state)
        print(f"ASSESSMENT processing completed in {time.time() - start_time:.2f} seconds")
        state.update(assessment_result)
        print_section("ASSESSMENT RESULT", state["assessment"])

        # Step 4: Plan
        print("\nProcessing PLAN component...")
        start_time = time.time()
        from src.soap_analysis import analyze_plan
        plan_result = analyze_plan(state)
        print(f"PLAN processing completed in {time.time() - start_time:.2f} seconds")
        state.update(plan_result)
        print_section("PLAN RESULT", state["plan"])

        # Step 5: Conversation
        print("\nProcessing PERSONAL CONVERSATION component...")
        start_time = time.time()
        from src.soap_analysis import analyze_conversation
        conversation_result = analyze_conversation(state)
        print(f"CONVERSATION processing completed in {time.time() - start_time:.2f} seconds")
        state.update(conversation_result)
        print_section("PERSONAL CONVERSATION RESULT", state["conversation_summary"])

        # Step 6: Final Summary
        print("\nCreating FINAL SUMMARY...")
        start_time = time.time()
        from src.soap_analysis import create_final_summary
        final_result = create_final_summary(state)
        print(f"FINAL SUMMARY created in {time.time() - start_time:.2f} seconds")
        state.update(final_result)
        print_section("FINAL SOAP SUMMARY", state["final_summary"])

    except FileNotFoundError:
        print(f"Error: The file '{TEST_FILE_PATH}' was not found.")
        print(f"Current file path is relative to: {__file__}")
    except Exception as e:
        import traceback
        print(f"Error: {str(e)}")
        print(traceback.format_exc())

# Run the test when executed directly
if __name__ == "__main__":
    run_debug_test()