import time
from llm import ask

question = ("A user writes: 'my badge won't open the lab door'. "
            "Which team should handle this: IT, Facilities, HR, or Finance? "
            "Answer with one word.")

# The first three runs pass temperature=0, which is what ask() would have used
# anyway. It is written out so you can see where the number goes.
for temperature in [0, 0, 0, 1.5, 1.5, 1.5]:
    start = time.time()
    reply = ask(question, temperature=temperature)
    seconds = time.time() - start
    print(f"temperature {temperature}:  {reply}   ({seconds:.1f} s)")
