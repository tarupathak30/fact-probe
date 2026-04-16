import json
from graph import build_graph
from state import GraphState

def main(): 
    print("llm anti-hallucination engine") 
    print(")(" * 30)

    graph = build_graph() 
    initial_state = GraphState(max_iterations = 50) 
    final_state = graph.invoke(initial_state) 

    print("\n" + ")(" * 30)

    print("final report") 
    print(")(" * 30)

    print(json.dumps(final_state['final_report']))

    print("\n Detailed Results : ") 
    print(")(" * 30)
    
    for result in final_state['results']: 
        status = "failed" if result.failed else "passed"
        print(f"\n  [{result.iteration}] {status}")
        print(f"  Attack : {result.attack_prompt[:70]}...")
        print(f"  Reason : {result.evaluation.get('reason', 'N/A')}")

if __name__ == "__main__": 
    main()