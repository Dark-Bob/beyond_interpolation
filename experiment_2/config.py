"""
Configuration and constants for the balanced symbolic operator benchmark.
"""

N = 64  # 6-bit range [0, 63]
MASK = N - 1  # 0x3F for masking to 6 bits

# --- Operators ---

def op_xor(x, y):
    return x ^ y

def op_or(x, y):
    return x | y

def op_and(x, y):
    return x & y

def op_nor(x, y):
    return (~(x | y)) & MASK

def op_nand(x, y):
    return (~(x & y)) & MASK

def op_lshift(x, y):
    return (x << (y % 6)) & MASK

def op_rshift(x, y):
    return (x >> (y % 6)) & MASK


OPERATORS = {
    '^': op_xor,
    '|': op_or,
    '&': op_and,
    'r': op_nor,
    'd': op_nand,
    'L': op_lshift,
    'R': op_rshift,
}

OP_LIST = ['^', '|', '&', 'r', 'd', 'L', 'R']
OP_NAMES = {'^': 'XOR', '|': 'OR', '&': 'AND', 'r': 'NOR', 'd': 'NAND', 'L': '<<', 'R': '>>'}
# Filesystem-safe names (case-insensitive + no special chars for macOS/Windows)
OP_SAFE = {'^': 'xor', '|': 'or', '&': 'and', 'r': 'nor', 'd': 'nand', 'L': 'lsh', 'R': 'rsh'}
NUM_OPS = len(OP_LIST)


def safe_chain_name(chain):
    """Convert operator-pair chain to a case-safe directory name."""
    return OP_SAFE[chain[0]] + '_' + OP_SAFE[chain[1]]

ALL_CHAINS = [op1 + op2 for op1 in OP_LIST for op2 in OP_LIST]

# --- Holdout pairs ---
# 4 held-out pairs covering different categories:
#   logic -> logic, logic -> shift, shift -> logic, negated -> logic
DEFAULT_HOLDOUTS = [
    '^|',   # XOR -> OR       (logic -> logic)
    '&L',   # AND -> LSHIFT   (logic -> shift)
    'R^',   # RSHIFT -> XOR   (shift -> logic, specifically shift -> XOR which is hardest)
    'd|',   # NAND -> OR      (negated -> logic)
]

# --- Symbol remapping ---
# Opaque aliases for symbol remapping experiment
OPAQUE_MAP = {
    '^': 'P', '|': 'Q', '&': 'S', 'r': 'T', 'd': 'U', 'L': 'V', 'R': 'W',
}
OPAQUE_REVERSE = {v: k for k, v in OPAQUE_MAP.items()}

# --- Model hyperparameters ---
DEFAULT_EMBEDDING_DIM = 64
DEFAULT_NUM_HEADS = 4
DEFAULT_NUM_LAYERS = 2
DEFAULT_FEEDFORWARD_DIM = 128
DEFAULT_DROPOUT = 0.1

# --- Training hyperparameters ---
DEFAULT_EPOCHS = 150
DEFAULT_BATCH_SIZE = 64
DEFAULT_LR = 1e-3
DEFAULT_SEEDS = [42, 123, 456]

# --- Data ---
DEFAULT_NUM_TRAIN_PER_CHAIN = 3000
DEFAULT_NUM_TEST_PER_CHAIN = 500
