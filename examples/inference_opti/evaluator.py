import importlib.util
import sys
import time

import torch

from openevolve.evaluation_result import EvaluationResult


def evaluate(file_path)->EvaluationResult:

    results = EvaluationResult(metrics={'combined_score': -1, 'performance_score': -1, 'correctness_score': 0})
    try:
        # Dynamically load the DETR class from the file_path
        spec = importlib.util.spec_from_file_location("evolved_module", file_path)
        module = importlib.util.module_from_spec(spec)
        sys.modules["evolved_module"] = module
        spec.loader.exec_module(module)

        # Extract the DETR class from the loaded module
        DETR = module.DETR

        # Now use the dynamically loaded DETR class
        pretrained_model = DETR.from_pretrained("detr-resnet50")
        data = torch.load('/Users/aseemsaxena/Downloads/codeflash_dev/openevolve/examples/inference_opti/dummy_data.pt')
        dummy_input = data['dummy_input']
        dummy_output = data['dummy_output']
        pretrained_model.eval()
        performance_score = -1
        correctness_score = 0
        with torch.no_grad():
            outputs = pretrained_model(dummy_input)
        if torch.allclose(outputs['pred_logits'], dummy_output['pred_logits']) and torch.allclose(outputs['pred_logits'], dummy_output['pred_logits']):
            correctness_score = 1
        else:
            results.metrics = {'combined_score': 0, 'performance_score': performance_score, 'correctness_score': correctness_score}
            return results
        all_times = []
        for i in range(10): #has some warmup iters
            start_time = time.perf_counter()
            outputs = pretrained_model(dummy_input)
            end_time = time.perf_counter()
            if i > 5:
                all_times.append(end_time - start_time)
        average_time = sum(all_times) / len(all_times)
        performance_score = 1 / (1 + average_time)
        results.metrics = {'combined_score': performance_score, 'performance_score': performance_score, 'correctness_score': correctness_score}
        return results
    except Exception as e:  # noqa: E722
        print(e)
        return results

if __name__ == '__main__':
    print(evaluate("initial_program.py"))