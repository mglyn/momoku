// SPDX-License-Identifier: GPL-3.0-only
//
// Copyright (C) 2024-2026 Momoku contributors
//
// This file is part of Momoku.

#pragma once

extern "C" {

const char* momoku_nnue_isa();
void* momoku_nnue_create(const char* path, char* error, int capacity);
void momoku_nnue_destroy(void* handle);
int momoku_nnue_probe(void* handle, const int* moves, int count, float* wdl);
int momoku_nnue_value(void* handle, const int* moves, int count);
void momoku_nnue_policy(void* handle, const int* moves, int count, const int* cands, int n, float* scores);
}
