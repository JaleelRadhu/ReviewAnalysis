Here are some examples to guide you:

{% for demo in demos %}
Example {{ loop.index }}:
Question: {{ demo.demo_text.question }}
Answer: {{ demo.demo_text.answer }}
Aspect: {{ demo.demo_text.aspect }}
Opinion: {{ demo.demo_text.opinion }}
Chosen category: {{ demo.demo_label.split('/')[-1] }}

{% endfor %}
