"""Run the course's asum.yo and display the CPU's trace as a table."""

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from cpu import ADR, AOK, HLT, INS, Y86Simulator


def main():
    program = Path(__file__).resolve().parent / "test" / "asum.yo"
    lines = program.read_text(encoding="utf-8").splitlines()
    instructions = {}
    for line in lines:
        encoded, _, assembly = line.partition("|")
        address, _, data = encoded.partition(":")
        if data.strip():
            instructions[int(address.strip(), 16)] = " ".join(assembly.partition("#")[0].split())

    cpu = Y86Simulator()
    cpu.load_program(lines)
    pc = cpu.PC
    with redirect_stdout(StringIO()):
        cpu.run()

    status = {AOK: "AOK", HLT: "HLT", ADR: "ADR", INS: "INS"}
    print("Step     PC  Instruction                  PC after            %rax  %rdi  %rsi   %rsp  ZF  STAT")
    for step, state in enumerate(cpu.trace, start=1):
        reg = state["REG"]
        next_pc = state["PC"]
        print(
            f"{step:>4}  {pc:#05x}  {instructions.get(pc, '?'):<27}  {next_pc:#05x}"
            f"  {reg['rax']:#16x}  {reg['rdi']:#04x}  {reg['rsi']:>4}"
            f"  {reg['rsp']:#05x}   {state['CC']['ZF']}   {status[state['STAT']]}"
        )
        pc = next_pc


if __name__ == "__main__":
    main()
