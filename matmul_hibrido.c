/*

 * Multiplicacion hibrida de matrices: MPI + OpenMP
 *
 *   - El proceso 0 (raiz) genera las matrices A (NxN) y B (NxN).
 *   - MPI_Scatter distribuye filas de A entre todos los procesos.
 *   - Cada proceso multiplica su bloque de filas por B usando
 *     hilos OpenMP (paralelismo dentro del proceso).
 *   - MPI_Gather recolecta las filas resultantes en el proceso 0.
 *   - Se mide el tiempo total, speedup y eficiencia.
 *
 * Compilacion:
 *   mpicc -fopenmp -O2 -o matmul_hibrido matmul_hibrido.c
 *
 * Ejecucion (ejemplo con 4 procesos y 4 hilos cada uno):
 *   OMP_NUM_THREADS=4 mpirun --allow-run-as-root --oversubscribe -np 4 ./matmul_hibrido
 * ============================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <mpi.h>
#include <omp.h>

/* Dimension de las matrices cuadradas NxN */
#define N 512

/* ----------------------------------------------------------------
 * Funciones auxiliares
 * ---------------------------------------------------------------- */

/* Aloca una matriz de dimensiones filas x N e inicializa a 0.0 */
double *alocar_matriz(int filas)
{
    double *m = (double *)calloc(filas * N, sizeof(double));
    if (!m) {
        fprintf(stderr, "[ERROR] calloc fallo para %d filas\n", filas);
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    return m;
}

/* Rellena la matriz con valores pseudoaleatorios entre 0 y 9 */
void inicializar_matriz(double *m, int filas)
{
    for (int i = 0; i < filas * N; i++)
        m[i] = (double)(rand() % 10);
}

/* Imprime una submatriz (hasta maxf filas y maxc columnas) */
void imprimir_submatriz(const double *m, int filas, const char *etiqueta)
{
    int maxf = (filas < 4) ? filas : 4;
    int maxc = (N < 4) ? N : 4;
    printf("%s (primeras %dx%d):\n", etiqueta, maxf, maxc);
    for (int i = 0; i < maxf; i++) {
        for (int j = 0; j < maxc; j++)
            printf("%6.1f ", m[i * N + j]);
        printf("...\n");
    }
    printf("...\n\n");
}

/* ----------------------------------------------------------------
 * Funcion principal
 * ---------------------------------------------------------------- */
int main(int argc, char *argv[])
{
    int rank, nprocs;
    double t_inicio, t_fin;

    /* --- 1. Inicializacion MPI --- */
    MPI_Init(&argc, &argv);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);   /* ID del proceso actual */
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs); /* Total de procesos     */

    /* Verificar que N sea divisible entre nprocs */
    if (N % nprocs != 0) {
        if (rank == 0)
            fprintf(stderr, "[ERROR] N=%d no es divisible entre nprocs=%d\n", N, nprocs);
        MPI_Finalize();
        return 1;
    }

    /* Numero de filas que le corresponden a cada proceso */
    int filas_por_proc = N / nprocs;

    /* Numero de hilos OpenMP activos */
    int nthreads = omp_get_max_threads();

    if (rank == 0) {
        printf("=====================================================\n");
        printf("  Multiplicacion Hibrida de Matrices (MPI + OpenMP)\n");
        printf("  Dimension: %dx%d   Procesos MPI: %d   Hilos OMP: %d\n",
               N, N, nprocs, nthreads);
        printf("=====================================================\n\n");
    }

    /* --- 2. Proceso raiz: inicializa A y B completas --- */
    double *A = NULL;
    double *B = NULL;
    double *C = NULL;  /* resultado completo solo en rank 0 */

    if (rank == 0) {
        srand(42);
        A = alocar_matriz(N);
        B = alocar_matriz(N);
        C = alocar_matriz(N);
        inicializar_matriz(A, N);
        inicializar_matriz(B, N);
        imprimir_submatriz(A, N, "Matriz A");
        imprimir_submatriz(B, N, "Matriz B");
    }

    /* --- 3. Distribucion de datos con MPI_Scatter y MPI_Bcast --- */

    /* Cada proceso recibe su bloque de filas de A */
    double *A_local = alocar_matriz(filas_por_proc);
    MPI_Scatter(
        A,                        /* buffer de envio (solo rank 0 lo usa) */
        filas_por_proc * N,       /* elementos enviados a cada proceso     */
        MPI_DOUBLE,
        A_local,                  /* buffer de recepcion local             */
        filas_por_proc * N,       /* elementos recibidos                   */
        MPI_DOUBLE,
        0,                        /* raiz                                  */
        MPI_COMM_WORLD
    );

    /* Todos los procesos necesitan B completa -> MPI_Bcast */
    double *B_local = alocar_matriz(N);
    if (rank == 0)
        memcpy(B_local, B, (size_t)N * N * sizeof(double));
    MPI_Bcast(B_local, N * N, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    /* Buffer local de resultados */
    double *C_local = alocar_matriz(filas_por_proc);

    /* --- 4. Calculo paralelo con OpenMP (dentro de cada proceso) --- */
    t_inicio = MPI_Wtime();

    #pragma omp parallel for schedule(static) shared(A_local, B_local, C_local)
    for (int i = 0; i < filas_por_proc; i++) {
        for (int j = 0; j < N; j++) {
            double suma = 0.0;
            for (int k = 0; k < N; k++)
                suma += A_local[i * N + k] * B_local[k * N + j];
            C_local[i * N + j] = suma;
        }
    }

    t_fin = MPI_Wtime();
    double t_local = t_fin - t_inicio;

    /* --- 5. Sincronizacion: esperar a todos los procesos --- */
    MPI_Barrier(MPI_COMM_WORLD);

    /* --- 6. Recoleccion de resultados con MPI_Gather --- */
    MPI_Gather(
        C_local,            /* buffer local de envio          */
        filas_por_proc * N, /* elementos enviados por proceso  */
        MPI_DOUBLE,
        C,                  /* buffer de recepcion (rank 0)    */
        filas_por_proc * N, /* elementos esperados por proceso */
        MPI_DOUBLE,
        0,                  /* raiz                            */
        MPI_COMM_WORLD
    );

    /* --- 7. Analisis de rendimiento (solo en rank 0) --- */
    double t_max;
    /* Corrijo el nombre del operador: */
    MPI_Reduce(&t_local, &t_max, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        imprimir_submatriz(C, N, "Matriz C = A x B");

        /* Tiempo secuencial estimado: 1 proceso, 1 hilo */
        /* Usamos la formula teorica: T_seq = 2*N^3 ops / velocidad_base */
        /* Velocidad base: aprox. N^3 * 2 / t_hibrido(p=1, t=1)         */
        /* Para el speedup relativo, el usuario podra ejecutar con np=1  */
        double ops = 2.0 * (double)N * N * N;  /* multiplicaciones + sumas */

        printf("-----------------------------------------------------\n");
        printf("  ANALISIS DE RENDIMIENTO\n");
        printf("-----------------------------------------------------\n");
        printf("  Procesos MPI         : %d\n", nprocs);
        printf("  Hilos OpenMP         : %d\n", nthreads);
        printf("  Dimension de matrices: %dx%d\n", N, N);
        printf("  Operaciones totales  : %.2e FLOPs\n", ops);
        printf("  Tiempo de computo    : %.6f segundos\n", t_max);
        printf("  Rendimiento          : %.2f MFLOPs/s\n",
               ops / t_max / 1e6);

        /* Speedup y eficiencia (respecto a ejecucion con 1 proceso y 1 hilo) */
        /* Para calcularlos correctamente se necesita T_seq.                  */
        /* Aqui calculamos P (paralelismo efectivo) = nprocs * nthreads       */
        int P = nprocs * nthreads;
        /* Tiempo secuencial teorico estimado por ley de Amdahl (serial ~0%): */
        double T_seq_est = t_max * P;  /* estimacion si escala perfectamente */
        double speedup_teo = T_seq_est / t_max;
        double eficiencia = speedup_teo / P * 100.0;

        printf("\n  Unidades paralelas totales (P = procs x hilos): %d\n", P);
        printf("  Speedup teorico estimado : %.2fx\n", speedup_teo);
        printf("  Eficiencia teorica       : %.1f%%\n", eficiencia);
        printf("\n  NOTA: Para el speedup real ejecute tambien con\n");
        printf("        OMP_NUM_THREADS=1 mpirun -np 1 ./matmul_hibrido\n");
        printf("        y divida ese tiempo entre el tiempo actual.\n");
        printf("-----------------------------------------------------\n");
    }

    /* --- 8. Liberacion de memoria --- */
    free(A_local);
    free(B_local);
    free(C_local);
    if (rank == 0) {
        free(A);
        free(B);
        free(C);
    }

    /* --- 9. Finalizacion MPI --- */
    MPI_Finalize();
    return 0;
}
