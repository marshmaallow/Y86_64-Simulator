import sys
import json
import operator
import struct

# --- 常量定义 ---
AOK, HLT, ADR, INS = 1, 2, 3, 4

RAX, RCX, RDX, RBX, RSP, RBP, RSI, RDI = 0, 1, 2, 3, 4, 5, 6, 7
R8, R9, R10, R11, R12, R13, R14, RNONE = 8, 9, 10, 11, 12, 13, 14, 15

I_HALT, I_NOP, I_RRMOVQ, I_IRMOVQ = 0, 1, 2, 3
I_RMMOVQ, I_MRMOVQ, I_ALU, I_JMP = 4, 5, 6, 7
I_CALL, I_RET, I_PUSHQ, I_POPQ = 8, 9, 10, 11

# 先用 icode 选行，再用阶段编号选列。每列独立编码，0 表示无额外操作。
FETCH, DECODE, EXECUTE, MEMORY, WRITE_BACK, PC_UPDATE = range(6)
SKIP = 0

# 取指：寄存器字节中的有效字段、8 字节常数可以用 | 组合。
F_RA, F_RB, F_CONST, F_HALT = 1, 2, 4, 8
# 译码：名称的两部分分别表示 A、B 两路从哪里读，NONE 表示不用。
D_RA_NONE, D_RA_RB, D_NONE_RB, D_NONE_SP, D_RA_SP, D_SP_SP = range(1, 7)
# 执行：根据指令传值、计算有效地址或新栈顶、进行运算、检查条件。
E_CMOV, E_CONST, E_ADDR, E_ALU, E_BRANCH, E_SP_DOWN, E_SP_UP = range(1, 8)
# 访存：以新算出的 valE 或旧栈顶 valA 为地址，读写 8 字节。
M_STORE_A, M_STORE_PC, M_LOAD_E, M_LOAD_A = range(1, 5)
# 写回：ALU 结果写 rB 或 %rsp，内存读数写 rA，popq 要同时写两路。
W_RB, W_COND_RB, W_SP, W_MEM_RA = 1, 2, 4, 8
P_NEXT, P_BRANCH, P_CALL, P_RETURN = range(1, 5)

STAGE_CONTROL_TABLE = (
    # Fetch            Decode      Execute    Memory       Write back     PC update   # icode
    (F_HALT,           SKIP,       SKIP,      SKIP,        SKIP,          SKIP),      # 0 halt
    (SKIP,             SKIP,       SKIP,      SKIP,        SKIP,          P_NEXT),    # 1 nop
    (F_RA|F_RB,        D_RA_NONE,  E_CMOV,    SKIP,        W_COND_RB,     P_NEXT),    # 2 rrmovq/cmovXX
    (F_RB|F_CONST,     SKIP,       E_CONST,   SKIP,        W_RB,          P_NEXT),    # 3 irmovq
    (F_RA|F_RB|F_CONST,D_RA_RB,    E_ADDR,    M_STORE_A,   SKIP,          P_NEXT),    # 4 rmmovq
    (F_RA|F_RB|F_CONST,D_NONE_RB,  E_ADDR,    M_LOAD_E,    W_MEM_RA,      P_NEXT),    # 5 mrmovq
    (F_RA|F_RB,        D_RA_RB,    E_ALU,     SKIP,        W_RB,          P_NEXT),    # 6 OPq
    (F_CONST,          SKIP,       E_BRANCH,  SKIP,        SKIP,          P_BRANCH),  # 7 jXX
    (F_CONST,          D_NONE_SP,  E_SP_DOWN, M_STORE_PC,  W_SP,          P_CALL),    # 8 call
    (SKIP,             D_SP_SP,    E_SP_UP,   M_LOAD_A,    W_SP,          P_RETURN),  # 9 ret
    (F_RA,             D_RA_SP,    E_SP_DOWN, M_STORE_A,   W_SP,          P_NEXT),    # A pushq
    (F_RA,             D_SP_SP,    E_SP_UP,   M_LOAD_A,    W_SP|W_MEM_RA, P_NEXT),    # B popq
)

ALU_FUNCTIONS = (operator.add, operator.sub, operator.and_, operator.xor)
MAX_IFUN = {I_RRMOVQ: 6, I_JMP: 6, I_ALU: 3}


class Y86Simulator:
    def __init__(self, mem_size=8192):
        self.REG_NAMES = {
            0: "rax", 1: "rcx", 2: "rdx", 3: "rbx", 4: "rsp", 5: "rbp", 6: "rsi", 7: "rdi",
            8: "r8", 9: "r9", 10: "r10", 11: "r11", 12: "r12", 13: "r13", 14: "r14"
        }
        self.mem_size = mem_size
        self.memory = bytearray(mem_size)
        self.PC = 0
        self.STAT = AOK
        
        self.REG = {i: 0 for i in range(15)}
        self.REG[RNONE] = 0 
        
        self.CC = {"ZF": 1, "SF": 0, "OF": 0}
        
        # CPU 内部暂存器 / 数据通路状态变量 (用于在多周期状态机的各阶段间传递当前指令的数据)
        self.icode = I_NOP
        self.ifun = 0
        self.rA = RNONE
        self.rB = RNONE
        self.valC = 0
        self.valP = 0
        self.valA = 0
        self.valB = 0
        self.valE = 0
        self.valM = 0
        self.Cnd = False

        self.trace = []

    # ---------------- 辅助方法 ----------------
    def to_signed64(self, val):
        """将无符号 64 位整数截断并转换为有符号补码整数"""
        val = val & 0xFFFFFFFFFFFFFFFF
        if val & 0x8000000000000000:
            val -= 0x10000000000000000
        return val
    
    def sign_extend(self, val, bits=64):
        """将指定位数的无符号整数转换为补码有符号整数"""
        sign_bit = 1 << (bits - 1)
        return (val & (sign_bit - 1)) - (val & sign_bit)
    
    def uint64(self, val):
        """将数值截断为 64 位无符号整数"""
        return val & 0xFFFFFFFFFFFFFFFF
        
    def read_mem(self, addr, size):
        """从指定内存地址读取指定字节数的数据，若地址越界则触发 ADR 异常"""
        if addr < 0 or addr + size > self.mem_size:
            self.STAT = ADR
            return 0
        data = self.memory[addr : addr+size]
        if size == 1:
            return data[0]
        elif size == 8:
            return struct.unpack('<Q', data)[0]
        return 0

    def write_mem(self, addr, size, val):
        """将数据写入指定的内存地址，若地址越界则触发 ADR 异常"""
        if addr < 0 or addr + size > self.mem_size:
            self.STAT = ADR
            return
        if size == 8:
            self.memory[addr : addr+size] = struct.pack('<Q', self.uint64(val))
            
    def check_cond(self, ifun):
        """根据当前条件码寄存器，判断跳转或条件传送是否满足"""
        zf, sf, of = self.CC["ZF"], self.CC["SF"], self.CC["OF"]
        if ifun == 0: return True                  
        if ifun == 1: return (sf ^ of) | zf        
        if ifun == 2: return sf ^ of               
        if ifun == 3: return zf                    
        if ifun == 4: return not zf                
        if ifun == 5: return not (sf ^ of)         
        if ifun == 6: return not (sf ^ of) and not zf 
        return False

    # ---------------- 六阶段数据通路 ----------------
    
    def fetch(self):
        """解析操作码、寄存器与小端常数，valP 指向指令末尾之后的首字节。"""
        byte0 = self.read_mem(self.PC, 1)
        if self.STAT != AOK:
            return
        
        self.icode = byte0 >> 4
        self.ifun = byte0 & 0x0F
        
        if self.icode >= len(STAGE_CONTROL_TABLE):
            self.STAT = INS
            return
        if self.ifun > MAX_IFUN.get(self.icode, 0):
            self.STAT = INS
            return
        action = STAGE_CONTROL_TABLE[self.icode][FETCH]
        if action == F_HALT:
            self.STAT = HLT
            return

        addr = self.PC + 1
        self.rA = self.rB = RNONE
        self.valC = 0
        if action & (F_RA | F_RB):
            regs = self.read_mem(addr, 1)
            if self.STAT != AOK:
                return
            self.rA, self.rB = regs >> 4, regs & 0xF
            need_rA = bool(action & F_RA)
            need_rB = bool(action & F_RB)
            if (self.rA != RNONE) != need_rA or (self.rB != RNONE) != need_rB:
                self.STAT = INS
                return
            addr += 1
        if action & F_CONST:
            self.valC = self.read_mem(addr, 8)
            if self.STAT != AOK:
                return
            addr += 8
        self.valP = addr

    def decode(self):
        """按指令选出两个源寄存器，保存写回前的操作数。"""
        action = STAGE_CONTROL_TABLE[self.icode][DECODE]
        if action == SKIP:
            srcA, srcB = RNONE, RNONE
        elif action == D_RA_NONE:
            srcA, srcB = self.rA, RNONE
        elif action == D_RA_RB:
            srcA, srcB = self.rA, self.rB
        elif action == D_NONE_RB:
            srcA, srcB = RNONE, self.rB
        elif action == D_NONE_SP:
            srcA, srcB = RNONE, RSP
        elif action == D_RA_SP:
            srcA, srcB = self.rA, RSP
        elif action == D_SP_SP:
            srcA, srcB = RSP, RSP
        # else:
        #     raise ValueError(f"未知的译码动作：{action}")

        self.valA = self.REG[srcA]
        self.valB = self.REG[srcB]

    def execute(self):
        """计算运算结果、有效地址或新栈顶。只有 OPq 更新条件码。"""
        action = STAGE_CONTROL_TABLE[self.icode][EXECUTE]
        if action in (SKIP, E_BRANCH):
            result = 0
        elif action == E_CMOV:
            result = self.valA
        elif action == E_CONST:
            result = self.valC
        elif action == E_ADDR:
            result = self.valB + self.valC
        elif action == E_ALU:
            a = self.sign_extend(self.valA)
            b = self.sign_extend(self.valB)
            result = ALU_FUNCTIONS[self.ifun](b, a)
            signed_result = self.to_signed64(result)
            self.CC.update(ZF=int(signed_result == 0), SF=int(signed_result < 0),
                           OF=int(result != signed_result))
        elif action == E_SP_DOWN:
            result = self.valB - 8
        elif action == E_SP_UP:
            result = self.valB + 8
        # else:
        #     raise ValueError(f"未知的执行动作：{action}")

        self.valE = self.uint64(result)
        if action in (E_CMOV, E_BRANCH):
            self.Cnd = self.check_cond(self.ifun)
        else:
            self.Cnd = False

    def memory_stage(self):
        """用 valE 访问有效地址或新栈顶，用 valA 读取旧栈顶。"""
        action = STAGE_CONTROL_TABLE[self.icode][MEMORY]
        self.valM = 0
        if action in (M_STORE_A, M_STORE_PC):
            value = self.valP if action == M_STORE_PC else self.valA
            self.write_mem(self.valE, 8, value)
        elif action in (M_LOAD_E, M_LOAD_A):
            addr = self.valE if action == M_LOAD_E else self.valA
            self.valM = self.read_mem(addr, 8)

    def write_back(self):
        """先写 ALU 结果，再写内存读数，保证 popq %rsp 保留弹出的值。"""
        action = STAGE_CONTROL_TABLE[self.icode][WRITE_BACK]
        if action & W_SP:
            self.REG[RSP] = self.valE
        elif action == W_RB or (action == W_COND_RB and self.Cnd):
            self.REG[self.rB] = self.valE
        if action & W_MEM_RA:
            self.REG[self.rA] = self.valM

    def update_pc(self):
        """根据调用目标、跳转条件或返回地址选择下一条指令。"""
        action = STAGE_CONTROL_TABLE[self.icode][PC_UPDATE]
        if action == P_CALL or (action == P_BRANCH and self.Cnd):
            self.PC = self.valC
        elif action == P_RETURN:
            self.PC = self.valM
        elif action in (P_NEXT, P_BRANCH):
            self.PC = self.valP

    # ---------------- JSON 序列化输出 ----------------
    def dump_state(self):
        """将当前状态转存为字典"""
        mem_dump = {}
        for addr in range(0, self.mem_size, 8):
            val = struct.unpack('<q', self.memory[addr:addr+8])[0]
            if val != 0:
                mem_dump[str(addr)] = val

        state = {
            "CC": dict(self.CC),
            "MEM": mem_dump,
            "PC": self.PC,
            "REG": {self.REG_NAMES[k]: self.to_signed64(v) for k, v in sorted(self.REG.items()) if k != RNONE},
            "STAT": self.STAT
        }
        self.trace.append(state)

    # ---------------- 入口流转 ----------------
    def load_program(self, file_obj):
        """解析器 Parser"""
        for line in file_obj:
            idx = line.find('|')
            code_part = line[:idx].strip() if idx != -1 else line.strip()
            if not code_part: continue
            if ':' in code_part:
                addr_str, data_str = code_part.split(':', 1)
                addr_str, data_str = addr_str.strip(), data_str.strip()
                if addr_str and data_str:
                    addr = int(addr_str, 16)
                    data_bytes = bytes.fromhex(data_str)
                    for i, b in enumerate(data_bytes):
                        if addr + i < len(self.memory):
                            self.memory[addr + i] = b

    def run(self):
        """主循环：时钟步进"""
        while self.STAT == AOK:
            self.fetch()
            if self.STAT != AOK: 
                self.dump_state()
                break
                
            self.decode()
            self.execute()
            self.memory_stage()
            
            self.write_back()
            
            if self.STAT != AOK: 
                self.dump_state()
                break
                
            self.update_pc()
            self.dump_state()
            
        print(json.dumps(self.trace, indent=4))

if __name__ == "__main__":
    sim = Y86Simulator()
    sim.load_program(sys.stdin)
    sim.run()
