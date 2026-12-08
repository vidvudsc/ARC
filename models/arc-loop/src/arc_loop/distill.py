import torch
import torch.nn.functional as F


class TeacherDistiller:
    def __init__(self, name, device, alpha=0.3, temp=2.0, topk=64, bf16: bool = False):
        from transformers import AutoModelForCausalLM

        self.bf16 = bf16 and torch.device(device).type == "cuda"
        self.teacher = (
            AutoModelForCausalLM.from_pretrained(
                name, dtype=torch.bfloat16 if self.bf16 else torch.float32
            )
            .to(device)
            .eval()
            .requires_grad_(False)
        )
        if not 0 <= alpha <= 1 or temp <= 0 or topk < 1:
            raise ValueError("Invalid distillation parameters")
        self.alpha, self.temp, self.topk = alpha, temp, topk

    def blend(self, x, labels, output, eos_id=None):
        with (
            torch.no_grad(),
            torch.autocast(x.device.type, torch.bfloat16, enabled=self.bf16),
        ):
            logits = self.teacher(x, use_cache=False).logits
            values, ids = logits.topk(min(self.topk, logits.size(-1)))
            del logits
            target = (values.float() / self.temp).softmax(-1)
        student = output.final_logits.gather(-1, ids).float() / self.temp
        kl = F.kl_div(student.log_softmax(-1), target, reduction="none").sum(-1)
        valid = labels != -100
        mean_kl = kl.masked_fill(~valid, 0).sum() / valid.sum().clamp_min(1)
        return (1 - self.alpha) * output.loss + self.alpha * self.temp**2 * mean_kl
