/**************************************************************************
* Microsoft COCO Toolbox.      version 2.0
* Data, paper, and tutorials available at:  http://mscoco.org/
* Code written by Piotr Dollar and Tsung-Yi Lin, 2015.
* Licensed under the Simplified BSD License [see coco/license.txt]
**************************************************************************/
#pragma once

typedef unsigned int uint;
typedef unsigned long siz;
typedef unsigned char byte;
typedef double* BB;
typedef struct { siz h, w, m; uint *cnts; } RLE;


void rleInit( RLE *R, siz h, siz w, siz m, uint *cnts );
void rleFree( RLE *R );


void rlesInit( RLE **R, siz n );
void rlesFree( RLE **R, siz n );


void rleEncode( RLE *R, const byte *mask, siz h, siz w, siz n );


byte rleDecode( const RLE *R, byte *mask, siz n );


void rleMerge( const RLE *R, RLE *M, siz n, int intersect );


void rleArea( const RLE *R, siz n, uint *a );


void rleIou( RLE *dt, RLE *gt, siz m, siz n, byte *iscrowd, double *o );


void rleNms( RLE *dt, siz n, uint *keep, double thr );


void bbIou( BB dt, BB gt, siz m, siz n, byte *iscrowd, double *o );


void bbNms( BB dt, siz n, uint *keep, double thr );


void rleToBbox( const RLE *R, BB bb, siz n );


void rleFrBbox( RLE *R, const BB bb, siz h, siz w, siz n );


void rleFrPoly( RLE *R, const double *xy, siz k, siz h, siz w );


char* rleToString( const RLE *R );


void rleFrString( RLE *R, char *s, siz h, siz w );
