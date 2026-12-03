BASE := ../dense
SHARED := ../../../../shared
ARCH ?= sm86
BUILD := build$(if $(filter-out sm86,$(ARCH)),-$(ARCH),)
ifeq ($(ARCH),sm80)
ARCH_UPPER := SM80
ARCH_ASMFLAGS := -DGPU_TARGET_GA100 -DSM80_ZERO_I2F -DGA100_DELTA_1W -DGA100_Q8_PIPE -DGA100_FUSE_DECODE
else
ARCH_UPPER := SM86
ARCH_ASMFLAGS :=
endif
ASM := nasm $(ARCH_ASMFLAGS) $(ASMFLAGS) -Werror -f elf64 -I./ -I$(BUILD)/ -I../../../runtime/http-server/ -I$(BASE)/ -I$(SHARED)/
DISASM ?= nvdisasm
OBJS := $(addprefix $(BUILD)/,main.o kernels.o nvrm.o math.o syscalls.o tokenizer.o pretok.o)
.PHONY: all verify clean smoke_sm80
ifeq ($(ARCH),sm80)
all: $(BUILD)/qwen35 $(BUILD)/qwen35_tp_sm80 $(BUILD)/smoke_tp_sm80
else
all: $(BUILD)/qwen35
endif
clean:
	rm -rf build build-*
$(BUILD):
	mkdir -p $@
$(BUILD)/main.o: main.asm $(wildcard *.inc) gguf_qwen35.asm $(wildcard host_*.asm) | $(BUILD)
	$(ASM) -o $@ $<
$(BUILD)/q8_imma.inc: base_kernels/kernels_prefill_sm86.asm Makefile | $(BUILD)
	awk '/^; PREFILL KERNEL / { keep = ($$4 == "3:" || $$4 == "5:" || $$4 == "5A2:" || $$4 == "5B:") } keep { if ($$0 == "align 256") print "KERNEL_ALIGN"; else print }' $< > $@
$(BUILD)/decode_quant.inc: base_kernels/kernels_q4k_dp4a_sm86.asm Makefile | $(BUILD)
	awk '/^; KERNEL / { keep = ($$3 == "1:" || $$3 == "6:") } /^%macro EMIT_Q4K_DP4A_COMPUTE/ { macro = 1 } /^%macro EMIT_Q6K_DP4A_LD_A/ { keep = 1 } keep || macro { if ($$0 == "align 256") print "KERNEL_ALIGN"; else print } /^%endmacro/ { macro = 0 }' $< > $@
$(BUILD)/kernels.o: kernels.asm $(BUILD)/decode_quant.inc kernels_dp4a.asm $(BUILD)/q8_imma.inc kernels_decode.asm kernels_prefill.asm kernels_attention.asm kernels_tp.asm sass_qwen35_ext.inc $(BASE)/sass_sm86.inc | $(BUILD)
	$(ASM) -o $@ $<
$(BUILD)/nvrm.o: $(BASE)/nvrm.asm $(BASE)/nvrm_consts.inc | $(BUILD)
	$(ASM) -o $@ $<
$(BUILD)/tokenizer.o: $(SHARED)/tokenizer.asm $(SHARED)/constants.inc | $(BUILD)
	$(ASM) -o $@ $<
$(BUILD)/pretok.o: $(SHARED)/pretok.asm $(SHARED)/unicode.inc | $(BUILD)
	(cd $(SHARED) && nasm $(ASMFLAGS) -Werror -f elf64 -o $(CURDIR)/$@ pretok.asm)
$(BUILD)/math.o: $(SHARED)/math.asm $(SHARED)/isa.inc | $(BUILD)
	$(ASM) -o $@ $<
$(BUILD)/syscalls.o: $(SHARED)/syscalls.asm $(SHARED)/constants.inc | $(BUILD)
	$(ASM) -o $@ $<
$(BUILD)/qwen35: $(OBJS)
	ld -static -nostdlib -z noexecstack -o $@ $^
$(BUILD)/qwen35_tp_sm80: $(OBJS)
	ld -static -nostdlib -z noexecstack -o $@ $^
$(BUILD)/smoke_sm80.o: smoke_sm80.asm $(BASE)/nvrm_consts.inc $(BASE)/sass_sm86.inc | $(BUILD)
	nasm -DGPU_TARGET_GA100 $(ASMFLAGS) -Werror -f elf64 -I./ -I$(BASE)/ -I$(SHARED)/ -o $@ $<
$(BUILD)/nvrm_sm80.o: $(BASE)/nvrm.asm $(BASE)/nvrm_consts.inc | $(BUILD)
	nasm -DGPU_TARGET_GA100 $(ASMFLAGS) -Werror -f elf64 -I./ -I$(BASE)/ -I$(SHARED)/ -o $@ $<
$(BUILD)/smoke_sm80: $(BUILD)/smoke_sm80.o $(BUILD)/nvrm_sm80.o $(BUILD)/syscalls.o
	ld -static -nostdlib -z noexecstack -o $@ $^
smoke_sm80: $(BUILD)/smoke_sm80
$(BUILD)/smoke_tp_sm80.o: smoke_tp_sm80.asm $(BASE)/nvrm_consts.inc $(BASE)/sass_sm86.inc | $(BUILD)
	nasm -DGPU_TARGET_GA100 -DSM80_ZERO_I2F $(ASMFLAGS) -Werror -f elf64 -I./ -I$(BASE)/ -I$(SHARED)/ -o $@ $<
$(BUILD)/smoke_tp_sm80: $(BUILD)/smoke_tp_sm80.o $(BUILD)/nvrm_sm80.o $(BUILD)/syscalls.o
	ld -static -nostdlib -z noexecstack -o $@ $^
verify: $(BUILD)/qwen35
	objcopy -O binary -j .rodata $(BUILD)/kernels.o $(BUILD)/$(ARCH).bin
	$(DISASM) -b $(ARCH_UPPER) $(BUILD)/$(ARCH).bin >$(BUILD)/$(ARCH).dis
	python3 tests/verify_sass.py --arch $(ARCH_UPPER) $(BUILD)/$(ARCH).bin $(BUILD)/$(ARCH).dis
ifeq ($(ARCH),sm80)
	python3 ../../../tools/sass-toolchain/sass.py verify --arch SM80 --nvdisasm $(DISASM) $(BUILD)/kernels.o
endif
	! readelf -l $(BUILD)/qwen35 | grep INTERP
	wc -c $(BUILD)/$(ARCH).bin $(BUILD)/qwen35
