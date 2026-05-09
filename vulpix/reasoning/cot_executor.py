"""
Chain-of-Thought executor for reasoning with step-by-step verification
"""

import torch
from typing import List, Dict, Any, Tuple
import json


class CoTExecutor:
    """
    Chain-of-Thought executor: handles multi-step reasoning with tool execution.
    """
    
    def __init__(self, model, tokenizer, max_steps: int = 10, tool_timeout: float = 30.0):
        self.model = model
        self.tokenizer = tokenizer
        self.max_steps = max_steps
        self.tool_timeout = tool_timeout
        self.tools = {}
        self.reasoning_trace = []
    
    def register_tool(self, name: str, func: callable):
        """Register a tool for external execution"""
        self.tools[name] = func
    
    def execute_step(
        self,
        prompt: str,
        history: List[Dict[str, str]],
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Execute single reasoning step with CoT prompting.
        
        Returns:
            thought: Next reasoning step
            step_info: Metadata about step (tool calls, confidence, etc.)
        """
        # Format CoT prompt
        cot_prompt = self._format_cot_prompt(prompt, history)
        
        # Generate next step
        with torch.no_grad():
            outputs = self.model.generate(
                input_ids=self.tokenizer(cot_prompt, return_tensors="pt")["input_ids"],
                max_length=512,
                temperature=0.7,
            )
        
        thought = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Parse for tool calls
        tool_calls = self._parse_tool_calls(thought)
        tool_results = {}
        
        for tool_name, args in tool_calls:
            if tool_name in self.tools:
                try:
                    result = self.tools[tool_name](**args)
                    tool_results[f"{tool_name}({args})"] = result
                except Exception as e:
                    tool_results[f"{tool_name}({args})"] = f"Error: {str(e)}"
        
        step_info = {
            "thought": thought,
            "tool_calls": tool_calls,
            "tool_results": tool_results,
            "confidence": self._estimate_confidence(thought),
        }
        
        self.reasoning_trace.append(step_info)
        
        return thought, step_info
    
    def reason(self, prompt: str, verbose: bool = False) -> Dict[str, Any]:
        """
        Execute full reasoning chain until completion or max steps.
        
        Returns:
            reasoning_result: Dict with final answer and full trace
        """
        history = []
        
        for step_idx in range(self.max_steps):
            thought, step_info = self.execute_step(prompt, history)
            history.append({"role": "assistant", "content": thought})
            
            if verbose:
                print(f"\n[Step {step_idx + 1}]")
                print(f"Thought: {thought[:200]}...")
                if step_info["tool_calls"]:
                    print(f"Tools: {step_info['tool_calls']}")
            
            # Check if reasoning is complete
            if self._is_reasoning_complete(thought):
                break
        
        # Extract final answer
        final_answer = self._extract_final_answer(history)
        
        return {
            "prompt": prompt,
            "reasoning_trace": self.reasoning_trace,
            "final_answer": final_answer,
            "num_steps": len(self.reasoning_trace),
        }
    
    def _format_cot_prompt(self, prompt: str, history: List[Dict]) -> str:
        """Format prompt with CoT instructions"""
        cot_instruction = """Let's think step-by-step:
1. First, I'll break down the problem
2. Then, I'll identify what tools or calculations I need
3. I'll execute those steps
4. Finally, I'll verify the answer

Reasoning:"""
        
        messages = [{"role": "user", "content": f"{prompt}\n\n{cot_instruction}"}]
        
        # Add conversation history
        for msg in history[-5:]:  # Keep last 5 exchanges
            messages.append(msg)
        
        # Format as string
        formatted = "\n".join(f"{msg['role']}: {msg['content']}" for msg in messages)
        return formatted
    
    def _parse_tool_calls(self, text: str) -> List[Tuple[str, dict]]:
        """Parse tool calls from model output like [TOOL: func_name(arg1=val1)]"""
        tool_calls = []
        import re
        
        pattern = r"\[TOOL:\s*(\w+)\((.*?)\)\]"
        matches = re.findall(pattern, text)
        
        for tool_name, args_str in matches:
            try:
                # Parse arguments
                args = {}
                if args_str:
                    for arg in args_str.split(","):
                        key, val = arg.split("=")
                        args[key.strip()] = val.strip().strip('"\'')
                tool_calls.append((tool_name, args))
            except Exception:
                continue
        
        return tool_calls
    
    def _is_reasoning_complete(self, text: str) -> bool:
        """Check if reasoning has reached conclusion"""
        completion_signals = ["therefore", "in conclusion", "final answer", "so the answer is"]
        return any(signal in text.lower() for signal in completion_signals)
    
    def _extract_final_answer(self, history: List[Dict]) -> str:
        """Extract final answer from history"""
        for msg in reversed(history):
            if msg["role"] == "assistant":
                # Look for answer patterns
                text = msg["content"]
                if "answer" in text.lower():
                    lines = text.split("\n")
                    for line in reversed(lines):
                        if line.strip():
                            return line.strip()
        return history[-1]["content"] if history else ""
    
    def _estimate_confidence(self, text: str) -> float:
        """Estimate confidence of current reasoning step"""
        confidence_words = {
            "certainly": 0.95,
            "definitely": 0.90,
            "likely": 0.70,
            "probably": 0.65,
            "might": 0.40,
            "uncertain": 0.30,
        }
        
        text_lower = text.lower()
        confidences = [v for k, v in confidence_words.items() if k in text_lower]
        
        return sum(confidences) / len(confidences) if confidences else 0.5


class ToolExecutor:
    """
    Safe executor for external tools with timeout and error handling.
    """
    
    def __init__(self, timeout: float = 30.0):
        self.timeout = timeout
        self.execution_history = []
    
    def execute(self, tool_name: str, func: callable, args: Dict[str, Any]) -> Any:
        """
        Execute tool with timeout and error handling.
        """
        import signal
        
        def timeout_handler(signum, frame):
            raise TimeoutError(f"Tool execution timed out after {self.timeout}s")
        
        try:
            # Set timeout
            signal.signal(signal.SIGALRM, timeout_handler)
            signal.alarm(int(self.timeout))
            
            # Execute
            result = func(**args)
            
            # Cancel timeout
            signal.alarm(0)
            
            # Log execution
            self.execution_history.append({
                "tool": tool_name,
                "args": args,
                "result": result,
                "status": "success",
            })
            
            return result
        
        except TimeoutError as e:
            self.execution_history.append({
                "tool": tool_name,
                "args": args,
                "error": str(e),
                "status": "timeout",
            })
            return None
        
        except Exception as e:
            self.execution_history.append({
                "tool": tool_name,
                "args": args,
                "error": str(e),
                "status": "error",
            })
            return None
