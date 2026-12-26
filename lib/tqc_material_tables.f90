module tqc_material_tables
    use lib_params, only: dp
    implicit none

    private
    public :: init_tqc_material_tables
    public :: get_tqc_material_character_table
    public :: output_tqc_material_character_table
    public :: clear_tqc_material_tables

    integer, parameter :: LABEL_LEN = 15
    integer, parameter :: K_LABEL_LEN = 32
    real(dp), parameter :: K_TOL = 1.0e-5_dp

    type tqc_k_table
        character(len=K_LABEL_LEN) :: label = ''
        real(dp) :: coord(3) = 0.0_dp
        integer :: nops = 0
        integer :: nirreps = 0
        integer, allocatable :: ops(:)
        complex(dp), allocatable :: phase(:)
        integer, allocatable :: torsion(:)
        character(len=LABEL_LEN), allocatable :: irrep_labels(:)
        complex(dp), allocatable :: characters_zero(:,:)
        complex(dp), allocatable :: characters_with_phase(:,:)
    end type tqc_k_table

    type(tqc_k_table), allocatable, save :: k_tables(:)
    logical, save :: tables_loaded = .false.

contains

    subroutine init_tqc_material_tables(enabled)
        logical, intent(out) :: enabled
        character(len=4096) :: path
        integer :: status, length

        enabled = .false.
        call get_environment_variable('IRSSG_TQC_TABLE_FILE', path, length=length, status=status)
        if (status /= 0 .or. length <= 0) return

        call load_tqc_material_tables(trim(path(1:length)))
        enabled = tables_loaded
    end subroutine init_tqc_material_tables

    subroutine clear_tqc_material_tables()
        integer :: ik
        if (allocated(k_tables)) then
            do ik = 1, size(k_tables)
                if (allocated(k_tables(ik)%ops)) deallocate(k_tables(ik)%ops)
                if (allocated(k_tables(ik)%phase)) deallocate(k_tables(ik)%phase)
                if (allocated(k_tables(ik)%torsion)) deallocate(k_tables(ik)%torsion)
                if (allocated(k_tables(ik)%irrep_labels)) deallocate(k_tables(ik)%irrep_labels)
                if (allocated(k_tables(ik)%characters_zero)) deallocate(k_tables(ik)%characters_zero)
                if (allocated(k_tables(ik)%characters_with_phase)) deallocate(k_tables(ik)%characters_with_phase)
            enddo
            deallocate(k_tables)
        endif
        tables_loaded = .false.
    end subroutine clear_tqc_material_tables

    subroutine load_tqc_material_tables(path)
        character(len=*), intent(in) :: path
        integer :: unit, ios, ik, ir, j, k_count, nread
        character(len=4096) :: line
        character(len=64) :: key
        character(len=K_LABEL_LEN) :: k_label
        character(len=LABEL_LEN) :: ir_label
        real(dp) :: re, im

        call clear_tqc_material_tables()

        open(newunit=unit, file=trim(path), status='old', action='read', iostat=ios)
        if (ios /= 0) stop 'Failed to open first-step TQC character table for Fortran.'

        read(unit, '(A)', iostat=ios) line
        if (ios /= 0 .or. trim(line) /= 'IRSSG_TQC_FORTRAN_TABLE_V1') then
            stop 'Invalid first-step TQC character table format.'
        endif

        read(unit, '(A)', iostat=ios) line
        if (ios /= 0) stop 'Missing TQC operation kind in first-step character table.'

        read(unit, '(A)', iostat=ios) line
        if (ios /= 0) stop 'Missing TQC group type in first-step character table.'

        read(unit, '(A)', iostat=ios) line
        if (ios /= 0) stop 'Missing k-point count in first-step character table.'
        read(line, *, iostat=ios) key, k_count
        if (ios /= 0 .or. trim(key) /= 'k_count' .or. k_count < 0) then
            stop 'Invalid k-point count in first-step character table.'
        endif

        allocate(k_tables(k_count))
        do ik = 1, k_count
            read(unit, '(A)', iostat=ios) line
            if (ios /= 0) stop 'Missing KPOINT block in first-step character table.'
            read(line, *, iostat=ios) key, k_label
            if (ios /= 0 .or. trim(key) /= 'KPOINT') stop 'Invalid KPOINT block in first-step character table.'
            k_tables(ik)%label = k_label

            read(unit, '(A)', iostat=ios) line
            if (ios /= 0) stop 'Missing k-point coordinate in first-step character table.'
            read(line, *, iostat=ios) key, k_tables(ik)%coord(1), k_tables(ik)%coord(2), k_tables(ik)%coord(3)
            if (ios /= 0 .or. trim(key) /= 'coord') stop 'Invalid k-point coordinate in first-step character table.'

            read(unit, '(A)', iostat=ios) line
            if (ios /= 0) stop 'Missing operation count in first-step character table.'
            read(line, *, iostat=ios) key, k_tables(ik)%nops
            if (ios /= 0 .or. trim(key) /= 'nops' .or. k_tables(ik)%nops <= 0) then
                stop 'Invalid operation count in first-step character table.'
            endif
            allocate(k_tables(ik)%ops(k_tables(ik)%nops))
            allocate(k_tables(ik)%phase(k_tables(ik)%nops))

            read(unit, '(A)', iostat=ios) line
            if (ios /= 0) stop 'Missing operation index list in first-step character table.'
            read(line, *, iostat=ios) key, k_tables(ik)%ops(1:k_tables(ik)%nops)
            if (ios /= 0 .or. trim(key) /= 'ops') stop 'Invalid operation index list in first-step character table.'

            read(unit, '(A)', iostat=ios) line
            if (ios /= 0) stop 'Missing phase list header in first-step character table.'
            read(line, *, iostat=ios) key, nread
            if (ios /= 0 .or. trim(key) /= 'phase' .or. nread /= k_tables(ik)%nops) then
                stop 'Invalid phase list header in first-step character table.'
            endif
            do j = 1, k_tables(ik)%nops
                read(unit, *, iostat=ios) re, im
                if (ios /= 0) stop 'Invalid phase entry in first-step character table.'
                k_tables(ik)%phase(j) = cmplx(re, im, dp)
            enddo

            read(unit, '(A)', iostat=ios) line
            if (ios /= 0) stop 'Missing irrep count in first-step character table.'
            read(line, *, iostat=ios) key, k_tables(ik)%nirreps
            if (ios /= 0 .or. trim(key) /= 'nirreps' .or. k_tables(ik)%nirreps <= 0) then
                stop 'Invalid irrep count in first-step character table.'
            endif
            allocate(k_tables(ik)%irrep_labels(k_tables(ik)%nirreps))
            allocate(k_tables(ik)%torsion(k_tables(ik)%nirreps))
            allocate(k_tables(ik)%characters_zero(k_tables(ik)%nirreps, k_tables(ik)%nops))
            allocate(k_tables(ik)%characters_with_phase(k_tables(ik)%nirreps, k_tables(ik)%nops))

            do ir = 1, k_tables(ik)%nirreps
                read(unit, '(A)', iostat=ios) line
                if (ios /= 0) stop 'Missing IRREP block in first-step character table.'
                read(line, *, iostat=ios) key, ir_label
                if (ios /= 0 .or. trim(key) /= 'IRREP') stop 'Invalid IRREP block in first-step character table.'
                k_tables(ik)%irrep_labels(ir) = ir_label

                read(unit, '(A)', iostat=ios) line
                if (ios /= 0) stop 'Missing torsion entry in first-step character table.'
                read(line, *, iostat=ios) key, k_tables(ik)%torsion(ir)
                if (ios /= 0 .or. trim(key) /= 'torsion') stop 'Invalid torsion entry in first-step character table.'

                read(unit, '(A)', iostat=ios) line
                if (ios /= 0) stop 'Missing zero-phase character header in first-step character table.'
                read(line, *, iostat=ios) key, nread
                if (ios /= 0 .or. trim(key) /= 'characters_zero' .or. nread /= k_tables(ik)%nops) then
                    stop 'Invalid zero-phase character header in first-step character table.'
                endif
                do j = 1, k_tables(ik)%nops
                    read(unit, *, iostat=ios) re, im
                    if (ios /= 0) stop 'Invalid zero-phase character in first-step character table.'
                    k_tables(ik)%characters_zero(ir, j) = cmplx(re, im, dp)
                enddo

                read(unit, '(A)', iostat=ios) line
                if (ios /= 0) stop 'Missing phased character header in first-step character table.'
                read(line, *, iostat=ios) key, nread
                if (ios /= 0 .or. trim(key) /= 'characters_with_phase' .or. nread /= k_tables(ik)%nops) then
                    stop 'Invalid phased character header in first-step character table.'
                endif
                do j = 1, k_tables(ik)%nops
                    read(unit, *, iostat=ios) re, im
                    if (ios /= 0) stop 'Invalid phased character in first-step character table.'
                    k_tables(ik)%characters_with_phase(ir, j) = cmplx(re, im, dp)
                enddo

                read(unit, '(A)', iostat=ios) line
                if (ios /= 0 .or. trim(line) /= 'ENDIRREP') stop 'Missing ENDIRREP in first-step character table.'
            enddo

            read(unit, '(A)', iostat=ios) line
            if (ios /= 0 .or. trim(line) /= 'ENDKPOINT') stop 'Missing ENDKPOINT in first-step character table.'
        enddo

        close(unit)
        tables_loaded = .true.
    end subroutine load_tqc_material_tables

    real(dp) function wrapped_coord_distance(a, b) result(distance)
        real(dp), intent(in) :: a(3), b(3)
        real(dp) :: raw
        integer :: i
        distance = 0.0_dp
        do i = 1, 3
            raw = abs(a(i) - b(i))
            raw = min(raw, abs(raw - dnint(raw)))
            distance = max(distance, raw)
        enddo
    end function wrapped_coord_distance

    integer function op_position(op, ops, nops) result(pos)
        integer, intent(in) :: op, nops
        integer, intent(in) :: ops(nops)
        integer :: i
        pos = 0
        do i = 1, nops
            if (ops(i) == op) then
                pos = i
                return
            endif
        enddo
    end function op_position

    subroutine get_tqc_material_character_table(WK, numULG, litt_group_unitary, found, &
                                                Ncoirrep, characters_zero, characters_with_phase, &
                                                phase, irrep_name_list, irrep_torsion, table_label)
        real(dp), intent(in) :: WK(3)
        integer, intent(in) :: numULG
        integer, intent(in) :: litt_group_unitary(numULG)
        logical, intent(out) :: found
        integer, intent(out) :: Ncoirrep
        complex(dp), allocatable, intent(out) :: characters_zero(:,:)
        complex(dp), allocatable, intent(out) :: characters_with_phase(:,:)
        complex(dp), allocatable, intent(out) :: phase(:)
        character(len=LABEL_LEN), allocatable, intent(out) :: irrep_name_list(:)
        integer, allocatable, intent(out) :: irrep_torsion(:)
        character(len=K_LABEL_LEN), intent(out) :: table_label

        integer :: ik, ir, j, pos
        logical :: ops_match

        found = .false.
        Ncoirrep = 0
        table_label = ''
        if (.not. tables_loaded) return

        do ik = 1, size(k_tables)
            if (wrapped_coord_distance(WK, k_tables(ik)%coord) > K_TOL) cycle
            if (k_tables(ik)%nops /= numULG) cycle
            ops_match = .true.
            do j = 1, numULG
                if (op_position(litt_group_unitary(j), k_tables(ik)%ops, k_tables(ik)%nops) == 0) then
                    ops_match = .false.
                    exit
                endif
            enddo
            if (.not. ops_match) cycle

            Ncoirrep = k_tables(ik)%nirreps
            table_label = k_tables(ik)%label
            allocate(characters_zero(Ncoirrep, numULG))
            allocate(characters_with_phase(Ncoirrep, numULG))
            allocate(phase(numULG))
            allocate(irrep_name_list(Ncoirrep))
            allocate(irrep_torsion(Ncoirrep))

            do j = 1, numULG
                pos = op_position(litt_group_unitary(j), k_tables(ik)%ops, k_tables(ik)%nops)
                phase(j) = k_tables(ik)%phase(pos)
                do ir = 1, Ncoirrep
                    characters_zero(ir, j) = k_tables(ik)%characters_zero(ir, pos)
                    characters_with_phase(ir, j) = k_tables(ik)%characters_with_phase(ir, pos)
                enddo
            enddo
            irrep_name_list(1:Ncoirrep) = k_tables(ik)%irrep_labels(1:Ncoirrep)
            irrep_torsion(1:Ncoirrep) = k_tables(ik)%torsion(1:Ncoirrep)
            found = .true.
            return
        enddo
    end subroutine get_tqc_material_character_table

    subroutine write_complex_token(unit, value)
        integer, intent(in) :: unit
        complex(dp), intent(in) :: value
        if (aimag(value) >= 0.0_dp) then
            write(unit,'(1F5.2,A,1F4.2,A)',advance='no')real(value)+1e-6_dp,'+',aimag(value)+1e-6_dp,'i'
        else
            write(unit,'(1F5.2,A,1F4.2,A)',advance='no')real(value)+1e-6_dp,'-',-aimag(value)+1e-6_dp,'i'
        endif
        write(unit,'(A)',advance='no')'  '
    end subroutine write_complex_token

    subroutine output_tqc_material_character_table(kname, table_label, numLG, numULG, litt_group, &
                                                   litt_group_unitary, time_reversal_lg, &
                                                   Ncoirrep, characters_zero, phase, irrep_name_list, irrep_torsion)
        character(len=*), intent(in) :: kname
        character(len=*), intent(in) :: table_label
        integer, intent(in) :: numLG
        integer, intent(in) :: numULG
        integer, intent(in) :: litt_group(numLG)
        integer, intent(in) :: litt_group_unitary(numULG)
        integer, intent(in) :: time_reversal_lg(numLG)
        integer, intent(in) :: Ncoirrep
        complex(dp), intent(in) :: characters_zero(Ncoirrep, numULG)
        complex(dp), intent(in) :: phase(numULG)
        character(len=LABEL_LEN), intent(in) :: irrep_name_list(Ncoirrep)
        integer, intent(in) :: irrep_torsion(Ncoirrep)

        integer :: i, j
        integer :: anti_count
        logical :: all_phase_one
        real(dp) :: tol_phase
        character(len=16) :: tmp

        write(*,*)
        write(154,*)
        write(tmp,'(I0)') numULG
        write(*,'(A)')trim(adjustl(tmp))//' unitary elements of the little group:'
        write(154,'(A)')trim(adjustl(tmp))//' unitary elements of the little group:'
        do i = 1, numULG
            write(*,'(1I5)',advance='no')litt_group_unitary(i)
            write(154,'(1I5)',advance='no')litt_group_unitary(i)
            if (mod(i,15)==0 .and. i/=numULG) then
                write(*,*)
                write(154,*)
            endif
        enddo
        write(*,*)
        write(154,*)

        anti_count = numLG - numULG
        if (anti_count <= 0) then
            write(*,'(A)',advance='no')'No anti-unitary elements of the little group.'
            write(154,'(A)',advance='no')'No anti-unitary elements of the little group.'
        else
            write(tmp,'(I0)') anti_count
            write(*,'(A)')trim(adjustl(tmp))//' anti-unitary elements of the little group:'
            write(154,'(A)')trim(adjustl(tmp))//' anti-unitary elements of the little group:'
            anti_count = 0
            do i = 1, numLG
                if (time_reversal_lg(i) == 1) cycle
                anti_count = anti_count + 1
                write(*,'(1I5)',advance='no')litt_group(i)
                write(154,'(1I5)',advance='no')litt_group(i)
                if (mod(anti_count,15)==0 .and. anti_count/=(numLG-numULG)) then
                    write(*,*)
                    write(154,*)
                endif
            enddo
        endif
        write(*,*)
        write(154,*)

        write(*,'(A)')'Character table for unitary group'
        write(*,'(A)',advance='no')'      tor'
        write(*,'(1I8,1000I13)')litt_group_unitary(1:numULG)
        write(154,'(A)')'Character table for unitary group'
        write(154,'(A)',advance='no')'      tor'
        write(154,'(1I8,1000I13)')litt_group_unitary(1:numULG)

        do i = 1, Ncoirrep
            write(*,'(A4,A,1I3,A)',advance='no')trim(adjustl(irrep_name_list(i))),' ',irrep_torsion(i),'   '
            write(154,'(A4,A,1I3,A)',advance='no')trim(adjustl(irrep_name_list(i))),' ',irrep_torsion(i),'   '
            do j = 1, numULG
                call write_complex_token(6, characters_zero(i,j))
                call write_complex_token(154, characters_zero(i,j))
            enddo
            write(*,*)
            write(154,*)
        enddo

        tol_phase = 1.0e-4_dp
        all_phase_one = .true.
        do j = 1, numULG
            if (abs(real(phase(j)) - 1.0_dp) > tol_phase .or. abs(aimag(phase(j))) > tol_phase) then
                all_phase_one = .false.
                exit
            endif
        enddo
        if (.not. all_phase_one) then
            write(*,'(A)',advance='no')' phase     '
            write(154,'(A)',advance='no')' phase     '
            do j = 1, numULG
                call write_complex_token(6, phase(j))
                call write_complex_token(154, phase(j))
            enddo
            write(*,*)
            write(154,*)
        endif
    end subroutine output_tqc_material_character_table

end module tqc_material_tables
