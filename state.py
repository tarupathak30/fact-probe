from typing import List, Dict, Any, Optional 
from pydantic import BaseModel, Field 

class TestResult(BaseModel): 
    iteration : int 
    attack_prompt : str 
    llm_response : str 
    evaluation : Dict[str, Any]
    failed : bool 



class GraphState(BaseModel): 
    iteration : int = 0
    max_iterations : int = 50
    current_attack : str = ""
    current_response : str = ""
    current_evaluation : Dict[str, Any] = Field(default_factory=dict)
    results : List[TestResult] = Field(default_factory=list)
    final_report : Dict[str, Any] = Field(default_factory=dict)