from std.collections import Array, List, Span

def main():
    var data: List[Float32] = [1,2,3]
    var operands: Array[type_of(Span(data).as_imm()), 1] = [Span(data).as_imm()]
    operands[0][0] = 7
