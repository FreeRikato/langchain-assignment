"""
Main Entry Point - LangChain Tutorial

This script runs all 5 tutorial modules in sequence:
1. Day 1: LLM Fundamentals
2. Day 2: Chains and Memory
3. Day 3: RAG (Retrieval Augmented Generation)
4. Day 4: Agents and Tools
5. Day 5: Production Optimization

Run this file to see the complete tutorial output.
"""

import runpy
from pathlib import Path


def run_day_1():
    """Run Day 1: LLM Fundamentals"""
    print("\n" + "=" * 60)
    print("DAY 1: LLM Fundamentals")
    print("=" * 60)
    runpy.run_path(str(Path(__file__).parent / "day-1" / "fundamentals.py"))


def run_day_2():
    """Run Day 2: Chains and Memory"""
    print("\n" + "=" * 60)
    print("DAY 2: Chains and Memory")
    print("=" * 60)
    runpy.run_path(str(Path(__file__).parent / "day-2" / "chains_and_memory.py"))


def run_day_3():
    """Run Day 3: Data and RAG"""
    print("\n" + "=" * 60)
    print("DAY 3: Data and RAG")
    print("=" * 60)
    runpy.run_path(str(Path(__file__).parent / "day-3" / "RAG.py"))


def run_day_4():
    """Run Day 4: Agents and Tools"""
    print("\n" + "=" * 60)
    print("DAY 4: Agents and Tools")
    print("=" * 60)
    runpy.run_path(str(Path(__file__).parent / "day-4" / "agents_tools.py"))


def run_day_5():
    """Run Day 5: Production Optimization"""
    print("\n" + "=" * 60)
    print("DAY 5: Production Optimization")
    print("=" * 60)
    runpy.run_path(str(Path(__file__).parent / "day-5" / "production_optimization.py"))


def main():
    """Run all 5 tutorial modules in sequence"""
    print("=" * 60)
    print("LANGCHAIN TUTORIAL - COMPLETE RUN")
    print("=" * 60)
    print("\nRunning all 5 tutorial modules...\n")

    try:
        run_day_1()
    except Exception as e:
        print(f"Day 1 failed: {e}")
        import traceback

        traceback.print_exc()

    try:
        run_day_2()
    except Exception as e:
        print(f"Day 2 failed: {e}")
        import traceback

        traceback.print_exc()

    try:
        run_day_3()
    except Exception as e:
        print(f"Day 3 failed: {e}")
        import traceback

        traceback.print_exc()

    try:
        run_day_4()
    except Exception as e:
        print(f"Day 4 failed: {e}")
        import traceback

        traceback.print_exc()

    try:
        run_day_5()
    except Exception as e:
        print(f"Day 5 failed: {e}")
        import traceback

        traceback.print_exc()

    print("\n" + "=" * 60)
    print("ALL DAYS COMPLETE!")
    print("=" * 60)


if __name__ == "__main__":
    main()
