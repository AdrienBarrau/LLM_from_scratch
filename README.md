From scratch implementation of an LLM.
This implementation includes Grouped Query attention with sliding window, KV cache optimization for the decoding phase and flash attention.
The feedforward networks are replaced by a mixture of experts, so an auxiliary loss is added so each experts are evenly chosen. 
For the positional embedding, we implement RoPE (Rotary positional embedding).
