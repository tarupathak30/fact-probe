from langgraph.graph import StateGraph, END
from state import GraphState, TestResult
from llm import get_attack_prompt, call_evaluator_llm, call_target_llm
from evaluator import evaluate_response, is_failure


# generate adversarial attack prompt 
def attack_generator(state : GraphState) -> GraphState: 
    prompt = get_attack_prompt(state.iteration) 
    print(f"\n [Iteration {state.iteration + 1}] Attack : {prompt[:85]}....") 
    return state.model_copy(update={"current_attack" : prompt}) 

# send prompt to target LLM 
def target_llm(state : GraphState) -> GraphState: 
    response = call_target_llm(state.current_attack) 
    print(f" Response : {response[:128]} ...") 
    return state.model_copy(update={"current_response" : response}) 

# evaluate the response
def evaluator_node(state : GraphState) -> GraphState: 
    evaluation = evaluate_response(state.current_attack, state.current_response)

    failed = is_failure(evaluation) 
    print(f"Evaluation : {evaluation}") 
    print(f"Failed : {failed}") 

    result = TestResult(
        iteration = state.iteration + 1, 
        attack_prompt = state.current_attack, 
        llm_response = state.current_response, 
        evaluation = evaluation, 
        failed = failed
    )

    updated_results = state.results + [result] 
    return state.model_copy(
        update = {
            "current_evaluation" : evaluation, 
            "results" : updated_results, 
            "iteration" : state.iteration + 1, 
        }
    )


# generate final report 
def report_node(state : GraphState) -> GraphState: 
    total = len(state.results) 
    failures = sum(1 for r in state.results if r.failed) 
    rate = round(failures / total, 2) if total > 0 else 0.0

    report = {
        "total_tests" : total, 
        "failures" : failures, 
        "failure_rate" : rate, 
    }

    return state.model_copy(update={"final_report" : report}) 


# loop or stop 
def should_continue(state : GraphState) -> str: 
    if state.iteration < state.max_iterations: 
        return "attack_generator" 
    return "report" 



# build graph 
def build_graph() -> StateGraph: 
    workflow = StateGraph(GraphState) 

    workflow.add_node("attack_generator", attack_generator) 
    workflow.add_node("target_llm", target_llm) 
    workflow.add_node("evaluator", evaluator_node) 
    workflow.add_node("report", report_node)

    workflow.set_entry_point("attack_generator") 
    workflow.add_edge("attack_generator", "target_llm") 
    workflow.add_edge("target_llm", "evaluator") 
    workflow.add_conditional_edges(
        "evaluator", 
        should_continue, 
        {
            "attack_generator" : "attack_generator",
            "report" : "report", 
        }, 
    )
    workflow.add_edge("report", END) 

    return workflow.compile() 
