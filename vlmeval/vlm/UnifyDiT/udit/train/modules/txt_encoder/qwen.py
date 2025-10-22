import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class QwenEncoderModel:
    def __init__(
        self,
        text_len,
        dtype=torch.bfloat16,
        device=torch.cuda.current_device(),
        local_file_only=True,
        **kwargs
    ):
        self.text_len = text_len
        self.dtype = dtype
        self.device = device
        model_name = "Qwen/Qwen2-7B-Instruct"

        # load the tokenizer and the model
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_file_only=local_file_only)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype="auto",
            device_map="cpu",
            # local_file_only=local_file_only
        ).to(device, dtype)
        
    def __call__(self, texts, device):
        model_inputs = self.tokenizer(texts, padding="max_length", max_length=self.text_len, add_special_tokens=True, truncation=True, return_tensors="pt")
        input_ids, attention_mask = model_inputs['input_ids'], model_inputs['attention_mask']
        context = self.model(
            input_ids=input_ids.to(device),
            attention_mask=attention_mask.to(device),
            output_hidden_states=True,
            return_dict=True
        )
        context = context.hidden_states[-1]
        
        seq_lens = attention_mask.gt(0).sum(dim=1).long()
        context = torch.stack([
                    torch.cat(
                        [u[:v], u.new_zeros([self.text_len-v, *(u.shape[1:])])])
                    for u, v in zip(context, seq_lens)
                ])
        return context, seq_lens
        
        
if __name__ == "__main__":
    model = QwenEncoderModel(text_len=64, dtype=torch.bfloat16, device=torch.cuda.current_device())
    texts = ["Hello, how are you?", "I'm fine, thank you!"]
    context, seq_lens = model(texts, device=torch.cuda.current_device())
    print(context.shape, seq_lens)  # should print torch.Size([2, 64, hidden_size]) and tensor([5, 6])