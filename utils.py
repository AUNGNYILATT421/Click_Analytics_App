import streamlit as st

def new_line(n: int = 1) -> None:
    for i in range(n):
        st.write("\n")

def short_list(cols: list[str], limit: int = 5) -> str:
    # "`a`, `b`, `c` and 2 more" - keeps messages short when many columns are selected
    shown = ", ".join(f"`{c}`" for c in cols[:limit])
    return shown + (f" and {len(cols) - limit} more" if len(cols) > limit else "")
