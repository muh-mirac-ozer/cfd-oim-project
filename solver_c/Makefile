CC := $(shell for c in $(HOME)/opt/cfd-oim-env/bin/gcc /opt/homebrew/bin/gcc-15 /opt/homebrew/bin/gcc-14 /opt/homebrew/bin/gcc-13 /opt/homebrew/bin/gcc-12 gcc-14 gcc-15 gcc; do if command -v "$$c" >/dev/null 2>&1; then echo "$$c"; break; fi; done)
CFLAGS := -O3 -fopenmp -Wall -Wextra -std=c11
LDFLAGS := -lm

BIN_DIR := bin
SMOKE_TARGET := $(BIN_DIR)/oim_smoke_test
SDM_TARGET := $(BIN_DIR)/sdm_qoim

.PHONY: all run clean

all: $(SMOKE_TARGET) $(SDM_TARGET)

$(SMOKE_TARGET): oim_smoke_test.c
	@mkdir -p $(BIN_DIR)
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

$(SDM_TARGET): sdm_qoim.c
	@mkdir -p $(BIN_DIR)
	$(CC) $(CFLAGS) $< -o $@ $(LDFLAGS)

run: $(SMOKE_TARGET)
	./$(SMOKE_TARGET) ../exchange/smoke_test_oim.csv

clean:
	rm -rf $(BIN_DIR) *.o
