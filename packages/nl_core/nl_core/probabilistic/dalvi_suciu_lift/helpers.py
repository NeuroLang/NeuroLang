from nl_expr.logic.transformations import (
    AbsorbAssertedConjuncts,
    GuaranteeConjunction,
    MoveNegationsToAtoms,
    MoveQuantifiersUp,
    PushQuantifiersDown,
    RemoveTrivialOperations,
    RemoveUniversalPredicates,
)


AACN = AbsorbAssertedConjuncts()


GC = GuaranteeConjunction()


MNTA = MoveNegationsToAtoms()


MQU = MoveQuantifiersUp()


PQD = PushQuantifiersDown()


RTO = RemoveTrivialOperations()


RUP = RemoveUniversalPredicates()
