class ResponseEvaluator:

    def __init__(self, llm):
        self.llm = llm

    def check_hallucination(self, context, answer):

        prompt = f"""
        Check whether the generated answer
        is supported by the given context.

        Context:
        {context}

        Answer:
        {answer}

        Return structured output indicating
        whether the answer is grounded.
        """

        result = self.llm.invoke(prompt)
        print(result)
        return result