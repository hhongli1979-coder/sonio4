

# # from tvm import relay
# import akg
# import tvm
# x = tvm.var("x", shape=(1, 64, 56, 56))
# bias = relay.var("bias", shape=(64,))
# weight = relay.var("weight", shape=(64, 64, 3, 3))

# y = relay.layout_transform(x, "NCHW", "NCHW16c")
# w = relay.layout_transform(weight, "OIHW", "OIHW16i")
# import pdb;pdb.set_trace()