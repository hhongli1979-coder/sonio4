# import akg
# import tvm

# x = akg.tvm.placeholder((1, 64, 56, 56), name = "x")
# weight = akg.tvm.placeholder((64, 64, 3, 3), name = "weight")

# x_pack = akg.topi.layout_transform(x, "NCHW", "NCHW8c")
# weight_pack = akg.topi.layout_transform(weight, "OIHW", "OIHW8i8o")