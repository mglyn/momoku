// SPDX-License-Identifier: GPL-3.0-only
//
// Copyright (C) 2024-2026 Momoku contributors
//
// This file is part of Momoku.

#pragma once

#ifdef _WIN32
#ifdef MOMOKU_RAPFI_EXPORT
#define RAPFI_API __declspec(dllexport)
#else
#define RAPFI_API __declspec(dllimport)
#endif
#else
#ifdef MOMOKU_RAPFI_EXPORT
#define RAPFI_API __attribute__((visibility("default")))
#else
#define RAPFI_API
#endif
#endif

extern "C" {

RAPFI_API const char* momoku_nnue_isa();
RAPFI_API void* momoku_nnue_create(const char* path, char* error, int capacity);
RAPFI_API void momoku_nnue_destroy(void* handle);
RAPFI_API int momoku_nnue_probe(void* handle, const int* moves, int count, float* wdl);
RAPFI_API int momoku_nnue_value(void* handle, const int* moves, int count);
RAPFI_API void momoku_nnue_policy(void* handle, const int* moves, int count, const int* candidates, int candidateCount,
								  float* outScores);

}
