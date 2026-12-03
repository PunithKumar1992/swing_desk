from streamlit.testing.v1 import AppTest
at = AppTest.from_string("""
import sys; sys.path.insert(0, r'D:/Swing_desk_new')
from ui import theme, shell
theme.inject(); shell.header()
from views import ideas
ideas.render()
""", default_timeout=300)
at.run()
print("EXC", [e.value for e in at.exception])
txt = " ".join(m.value for m in at.markdown)
import re
print("cards", len(re.findall(r"Why this stock", txt)))
print(re.sub(r"<[^>]+>", " ", txt)[:1500])
