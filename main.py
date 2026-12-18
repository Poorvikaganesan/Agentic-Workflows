
import os
import json
import streamlit as st
from dotenv import load_dotenv
from google import genai
from concurrent.futures import ThreadPoolExecutor

load_dotenv()

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")

st.set_page_config(
    page_title="CareerPilot AI",
    page_icon="🎯",
    layout="wide"
)


@st.cache_resource
def get_client():
    if not API_KEY:
        raise ValueError("GEMINI_API_KEY is missing. Add it to your .env file.")
    return genai.Client(api_key=API_KEY)


import time

def ask_gemini(prompt):
    client = get_client()

    for attempt in range(3):
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=prompt
            )

            if not response.text:
                raise ValueError("Gemini returned an empty response.")

            return response.text

        except Exception as e:
            if "503" in str(e) and attempt < 2:
                time.sleep(5)
            else:
                raise


def prompt_chaining(profile, goal):
    step1 = ask_gemini(
        f"""
        You are a student career advisor.

        Analyze this student profile:
        {profile}

        Identify:
        1. Existing strengths
        2. Missing skills
        3. Areas that need improvement

        Present the analysis clearly.
        """
    )

    step2 = ask_gemini(
        f"""
        Based on the following student analysis, create a learning roadmap.

        Student analysis:
        {step1}

        Student's career goal:
        {goal}

        Divide the roadmap into beginner, intermediate and advanced levels.
        """
    )

    step3 = ask_gemini(
        f"""
        Create a practical 7-day preparation plan using this roadmap.

        Roadmap:
        {step2}

        Include daily topics, small practice tasks and expected outcomes.
        Keep the plan suitable for a beginner.
        """
    )

    return {
        "Student Analysis": step1,
        "Learning Roadmap": step2,
        "7-Day Preparation Plan": step3
    }


def routing_workflow(query):
    category = ask_gemini(
        f"""
        Classify the following student query into exactly one category:

        TECHNICAL
        APTITUDE
        INTERVIEW
        GENERAL

        Return only the category name.

        Student query:
        {query}
        """
    ).strip().upper()

    if "TECHNICAL" in category:
        category = "TECHNICAL"
        instruction = """
        Act as a technical interview tutor.
        Explain the concept simply and provide an example.
        Include a small coding exercise if relevant.
        """

    elif "APTITUDE" in category:
        category = "APTITUDE"
        instruction = """
        Act as an aptitude trainer.
        Explain the method step by step.
        Include a solved example and one practice question.
        """

    elif "INTERVIEW" in category:
        category = "INTERVIEW"
        instruction = """
        Act as a placement interview coach.
        Give a clear, professional and natural answer.
        Include important points the student should remember.
        """

    else:
        category = "GENERAL"
        instruction = """
        Act as a student career guidance assistant.
        Give a simple and useful answer.
        """

    answer = ask_gemini(
        f"""
        {instruction}

        Student query:
        {query}
        """
    )

    return category, answer


def parallelization_workflow(query, profile):
    tasks = {
        "Technical Agent": f"""
        Act as a technical preparation expert.
        Based on the student profile and request, suggest relevant
        programming and computer science preparation.

        Profile:
        {profile}

        Request:
        {query}
        """,

        "Aptitude Agent": f"""
        Act as an aptitude preparation expert.
        Suggest relevant quantitative aptitude, logical reasoning
        and verbal ability topics.

        Profile:
        {profile}

        Request:
        {query}
        """,

        "Interview Agent": f"""
        Act as a placement interview coach.
        Suggest relevant interview preparation, communication
        practice and HR interview activities.

        Profile:
        {profile}

        Request:
        {query}
        """
    }

    results = {}
    for name, prompt in tasks.items():
        results[name] = ask_gemini(prompt)

    return results


def orchestrator_workers_workflow(query, profile):
    plan = ask_gemini(
        f"""
        You are the orchestrator of a student career preparation system.

        Divide the student's request into exactly three independent tasks:
        1. Technical preparation
        2. Aptitude preparation
        3. Interview preparation

        Return ONLY valid JSON in this format:
        {{
            "technical_task": "task description",
            "aptitude_task": "task description",
            "interview_task": "task description"
        }}

        Student profile:
        {profile}

        Student request:
        {query}
        """
    )

    try:
        start = plan.find("{")
        end = plan.rfind("}") + 1
        task_plan = json.loads(plan[start:end])

    except (json.JSONDecodeError, ValueError):
        task_plan = {
            "technical_task": "Suggest technical skills and coding practice.",
            "aptitude_task": "Suggest aptitude and reasoning practice.",
            "interview_task": "Suggest interview preparation activities."
        }

    worker_prompts = {
        "Technical Worker": f"""
        Complete this task:
        {task_plan.get("technical_task", "")}

        Student profile:
        {profile}

        Original request:
        {query}
        """,

        "Aptitude Worker": f"""
        Complete this task:
        {task_plan.get("aptitude_task", "")}

        Student profile:
        {profile}

        Original request:
        {query}
        """,

        "Interview Worker": f"""
        Complete this task:
        {task_plan.get("interview_task", "")}

        Student profile:
        {profile}

        Original request:
        {query}
        """
    }

    with ThreadPoolExecutor(max_workers=3) as executor:
        futures = {
            name: executor.submit(ask_gemini, prompt)
            for name, prompt in worker_prompts.items()
        }

        worker_results = {
            name: future.result()
            for name, future in futures.items()
        }

    final_result = ask_gemini(
        f"""
        You are the final coordinator.

        Combine the following worker results into one organized
        and practical response for the student.

        Avoid unnecessary repetition.
        Give clear headings and actionable steps.

        Worker results:
        {json.dumps(worker_results, indent=2)}
        """
    )

    return plan, worker_results, final_result


def evaluator_optimizer_workflow(query, profile):
    current_answer = ask_gemini(
        f"""
        You are a student career preparation assistant.

        Student profile:
        {profile}

        Student request:
        {query}

        Provide a complete, accurate and useful answer.
        """
    )

    evaluation_history = []

    for attempt in range(2):
        evaluation = ask_gemini(
            f"""
            You are an evaluator reviewing an AI-generated response.

            Evaluate the response using these criteria:
            1. Accuracy
            2. Clarity
            3. Completeness
            4. Relevance to the student's request

            Student request:
            {query}

            Generated response:
            {current_answer}

            If the response is good, begin your answer with PASS.
            Otherwise, begin your answer with IMPROVE.

            Give a short explanation after the status.
            """
        )

        evaluation_history.append(evaluation)

        if evaluation.strip().upper().startswith("PASS"):
            break

        current_answer = ask_gemini(
            f"""
            Improve the following response using the evaluator's feedback.

            Original student request:
            {query}

            Previous response:
            {current_answer}

            Evaluator feedback:
            {evaluation}

            Produce a clearer, more accurate and complete final response.
            """
        )

    return current_answer, evaluation_history


st.title("🎯 CareerPilot AI")
st.subheader("Your Agentic Student Career Preparation Assistant")

st.write(
    "An AI-powered application that uses five agentic workflow "
    "patterns to support student career preparation."
)

st.divider()

with st.sidebar:
    st.header("Student Profile")

    student_name = st.text_input(
        "Student Name",
        placeholder="Enter your name"
    )

    education = st.text_input(
        "Education",
        placeholder="e.g. M.Sc. Decision and Computing Sciences"
    )

    skills = st.text_area(
        "Current Skills",
        placeholder="e.g. Python, SQL, Machine Learning"
    )

    career_goal = st.text_input(
        "Target Career Role",
        placeholder="e.g. AI/ML Engineer"
    )

    st.divider()

    workflow = st.selectbox(
        "Select Agentic Workflow",
        [
            "Prompt Chaining",
            "Routing",
            "Parallelization",
            "Orchestrator-Workers",
            "Evaluator-Optimizer"
        ]
    )

profile = f"""
Student Name: {student_name}
Education: {education}
Current Skills: {skills}
Career Goal: {career_goal}
"""

st.header(workflow)

workflow_descriptions = {
    "Prompt Chaining":
        "Breaks a complex task into sequential steps. "
        "The output of one step becomes the input of the next.",

    "Routing":
        "Identifies the type of student query and sends it "
        "to the appropriate specialized agent.",

    "Parallelization":
        "Runs multiple independent agents simultaneously "
        "and displays their individual results.",

    "Orchestrator-Workers":
        "An orchestrator divides a task among specialized workers "
        "and combines their results.",

    "Evaluator-Optimizer":
        "An evaluator checks the generated response and an optimizer "
        "improves it using the feedback."
}

st.info(workflow_descriptions[workflow])

if workflow == "Prompt Chaining":
    st.write("Generate a personalized career preparation roadmap.")

    if st.button("Generate Career Roadmap", type="primary"):
        if not education or not career_goal:
            st.warning("Please enter your education and target career role.")
        else:
            try:
                with st.spinner("Running Prompt Chaining..."):
                    results = prompt_chaining(profile, career_goal)

                for heading, content in results.items():
                    st.subheader(heading)
                    st.markdown(content)

            except Exception as e:
                st.error(f"Error: {e}")


else:
    query = st.text_area(
        "Enter your request",
        placeholder="Example: Create a 7-day Python and SQL preparation plan."
    )

    if st.button("Run Workflow", type="primary"):
        if not query.strip():
            st.warning("Please enter your request.")
        else:
            try:
                with st.spinner(f"Running {workflow}..."):

                    if workflow == "Routing":
                        category, answer = routing_workflow(query)

                        st.success(f"Query routed to: {category}")
                        st.subheader("Agent Response")
                        st.markdown(answer)

                    elif workflow == "Parallelization":
                        results = parallelization_workflow(
                            query, profile
                        )

                        for heading, content in results.items():
                            st.subheader(heading)
                            st.markdown(content)

                    elif workflow == "Orchestrator-Workers":
                        plan, workers, final_result = (
                            orchestrator_workers_workflow(query, profile)
                        )

                        with st.expander("Orchestrator Task Plan"):
                            st.code(plan)

                        for heading, content in workers.items():
                            with st.expander(heading):
                                st.markdown(content)

                        st.subheader("Final Combined Result")
                        st.markdown(final_result)

                    elif workflow == "Evaluator-Optimizer":
                        final_answer, evaluations = (
                            evaluator_optimizer_workflow(query, profile)
                        )

                        st.subheader("Evaluation Process")

                        for index, evaluation in enumerate(
                            evaluations, start=1
                        ):
                            st.markdown(f"**Evaluation {index}**")
                            st.write(evaluation)

                        st.subheader("Optimized Final Response")
                        st.markdown(final_answer)

            except Exception as e:
                st.error(f"Something went wrong: {e}")


st.divider()

st.caption(
    "CareerPilot AI | Built using Python, Streamlit, "
    "Google Gemini API and Agentic Workflow Patterns"
)
